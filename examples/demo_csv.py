"""Generate a clearly labeled synthetic training CSV for the import CLI."""
import argparse,csv
from pathlib import Path
from drawertwin.model import Parameters
from drawertwin.synthetic import dataset

def main():
    a=argparse.ArgumentParser()
    a.add_argument("output",type=Path)
    args=a.parse_args()
    d=dataset(5,317,Parameters(2.5,4.2,2,5.5,1200))
    with args.output.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["recording_id","time_s","force_N","position_m"])
        for i,(force,position) in enumerate(zip(d.observed_force,d.observed_position)):
            for t,fo,po in zip(d.time,force,position):w.writerow([f"synthetic_{i+1}",f"{t:.8f}",f"{fo:.10g}",f"{po:.10g}"])

if __name__=="__main__": main()
