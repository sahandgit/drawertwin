"""Held-out replay and tolerance-aware contact timing metrics."""
import numpy as np
from .model import contact_events, Drawer

def event_metrics(reference,predicted,tolerance=.08):
    """Per-side ordered dynamic programming: maximize matches, then minimize total timing error."""
    if not np.isfinite(tolerance) or tolerance<0:
        raise ValueError("invalid tolerance")
    for side,time in [*reference,*predicted]:
        if side not in {"upper","lower"} or not np.isfinite(time):
            raise ValueError("invalid event side or time")
    all_errors=[]
    for side in ("upper","lower"):
        r=sorted(t for s,t in reference if s==side)
        p=sorted(t for s,t in predicted if s==side)
        # Each DP cell is a tuple of matched errors; tie-break on total time error.
        table=[[() for _ in range(len(p)+1)] for _ in range(len(r)+1)]
        for i,a in enumerate(r,1):
            for j,b in enumerate(p,1):
                choices=[table[i-1][j],table[i][j-1]]
                err=abs(a-b)
                if err<=tolerance:
                    choices.append(table[i-1][j-1]+(err,))
                table[i][j]=max(choices,key=lambda e:(len(e),-sum(e)))
        all_errors.extend(table[-1][-1])
    n=len(all_errors)
    return n,len(reference)-n,len(predicted)-n,all_errors

def evaluate(data,predicted,drawer=Drawer()):
    """Position/velocity errors at exact sample times; thresholded end-stop events."""
    pred=np.asarray(predicted)
    if pred.shape!=data.state.shape or not np.isfinite(pred).all():
        raise ValueError("prediction shape or finite check failed")
    err=pred-data.state
    allerr=[]; counts=np.zeros(3,dtype=int)
    for true,p in zip(data.state,pred):
        tp,miss,fp,errors=event_metrics(contact_events(data.time,true[:,0],drawer),contact_events(data.time,p[:,0],drawer))
        counts += [tp,miss,fp]
        allerr.extend(errors)
    tp,miss,fp=map(int,counts)
    return {"position_rmse_m":float(np.sqrt(np.mean(err[...,0]**2))),
            "velocity_rmse_m_per_s":float(np.sqrt(np.mean(err[...,1]**2))),
            "position_p95_abs_error_m":float(np.quantile(abs(err[...,0]),.95)),
            "matched_contacts":tp,"missed_contacts":miss,"false_contacts":fp,
            "contact_f1":float(2*tp/(2*tp+miss+fp)) if tp+miss+fp else 1.0,
            "matched_contact_mean_error_s":float(np.mean(allerr)) if allerr else None}
