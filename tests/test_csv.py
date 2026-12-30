from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import io
import json
import unittest
from contextlib import redirect_stdout
import numpy as np
from drawertwin.csvio import load_recordings, main
from drawertwin.model import Parameters
from drawertwin.synthetic import dataset

class CSVTests(unittest.TestCase):
    def test_bad_schema(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"bad.csv"
            p.write_text("x,v\n0,1\n")
            with self.assertRaises(ValueError):load_recordings(p)
    def test_unsynchronized_grid(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"bad.csv"
            with p.open("w") as f:
                f.write("recording_id,time_s,force_N,position_m\n")
                for name,dt in (("a",.01),("b",.02)):
                    for j in range(12):f.write(f"{name},{dt*j},1,.1\n")
            with self.assertRaises(ValueError):load_recordings(p)
    def test_full_cli_recovers_parameters(self):
        truth=Parameters(2.5,4.2,2,5.5,1200)
        d=dataset(3,317,truth,duration=4)
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"synthetic.csv";out=Path(tmp)/"calibration.json"
            with p.open("w",newline="") as f:
                w=csv.writer(f);w.writerow(["recording_id","time_s","force_N","position_m"])
                for i,(force,pos) in enumerate(zip(d.observed_force,d.observed_position)):
                    for row in zip([i]*len(d.time),d.time,force,pos):w.writerow(row)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main([str(p),"--out",str(out)]),0)
            result=json.loads(out.read_text())
            self.assertEqual(result["rank"],5)
            self.assertEqual(result["recordings"],3)
            recovered=np.array(list(result["parameters"].values()))
            self.assertLess(np.mean(abs(recovered-truth.as_array())/truth.as_array()),.12)

if __name__=="__main__":unittest.main()
