"""Calibrate from a user-supplied CSV of uniformly sampled force and position."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .model import Drawer
from .identify import calibrate

PARAMETER_NAMES=("mass_kg","viscous_N_s_per_m","coulomb_N","spring_N_per_m","stop_N_per_m")
COLS=("recording_id","time_s","force_N","position_m")

def load_recordings(path):
    """Read exact schema; recording IDs distinguish independent trajectories.

    Recordings must share uniform relative sampling times. Acquisition must
    synchronize force and position before loading; no silent interpolation.
    """
    with open(path,newline="",encoding="utf-8") as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or any(c not in reader.fieldnames for c in COLS):
            raise ValueError("CSV requires columns: "+", ".join(COLS))
        group={}
        for row in reader:
            rid=row["recording_id"]
            if not rid: raise ValueError("missing recording_id")
            try: item=[float(row[key]) for key in COLS[1:]]
            except (ValueError,TypeError) as e: raise ValueError("invalid numeric CSV row") from e
            if not np.isfinite(item).all(): raise ValueError("nonfinite CSV measurement")
            group.setdefault(rid,[]).append(item)
    if not group: raise ValueError("empty CSV")
    time=None; q=[]; f=[]
    for rid,rows in sorted(group.items()):
        a=np.asarray(rows); tau=a[:,0]-a[0,0]
        if len(tau)<7 or np.any(np.diff(tau)<=0):
            raise ValueError(f"recording {rid}: times must be unique, increasing and sufficiently long")
        if time is None: time=tau
        elif tau.shape!=time.shape or not np.allclose(tau,time,rtol=1e-7,atol=1e-9):
            raise ValueError("recordings must share a common relative time grid")
        f.append(a[:,1]);q.append(a[:,2])
    return time,np.asarray(q),np.asarray(f)

def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path)
    parser.add_argument("--lower",type=float,default=0.)
    parser.add_argument("--upper",type=float,default=.38)
    parser.add_argument("--vscale",type=float,default=.025)
    parser.add_argument("--method",choices=("weak","pointwise"),default="weak")
    parser.add_argument("--smoothing",type=int,default=15)
    parser.add_argument("--window",type=int,default=41)
    parser.add_argument("--stride",type=int,default=10)
    parser.add_argument("--out",type=Path)
    a=parser.parse_args(argv)
    t,q,f=load_recordings(a.csv)
    d=Drawer(a.lower,a.upper,a.vscale)
    result=calibrate(t,q,f,d,method=a.method,smooth=a.smoothing,window=a.window,stride=a.stride)
    summary={"parameters":dict(zip(PARAMETER_NAMES,result.params.as_array().tolist())),
        "rank":result.rank,"scaled_condition":result.condition,"rows":result.rows,
        "regression_rmse":result.regression_rmse,"regression_rmse_units":"N s" if a.method=="weak" else "N",
        "method":a.method,"recordings":len(q),"samples_per_recording":len(t),
        "assumption":"Compliant linear end stops and smoothed Coulomb friction; evaluate on independent recordings."}
    txt=json.dumps(summary,indent=2,allow_nan=False)
    if a.out: a.out.write_text(txt+"\n",encoding="utf-8")
    print(txt)
    return 0

if __name__=="__main__": main()
