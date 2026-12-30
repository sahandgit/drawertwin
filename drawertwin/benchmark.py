"""Benchmark using separate train, held-out nominal, and shifted synthetic records."""
import argparse, json
from pathlib import Path
import numpy as np
from .model import Drawer, Parameters, replay, contact_events
from .identify import calibrate, ExcitationError
from .synthetic import dataset, sampled_reference
from .metrics import evaluate

TRUTH=Parameters(2.5,4.2,2.0,5.5,1200.)
NOMINAL=Parameters(2.,2.5,1.2,3.,700.)
SHIFTED=Parameters(3.5,6.0,2.8,5.5,1200.)
DRAWER=Drawer()

def run(out,make_plots=True):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    train=dataset(10,317,TRUTH,DRAWER)
    validation=dataset(4,9013,TRUTH,DRAWER)
    test=dataset(8,1319,TRUTH,DRAWER)
    shifted=dataset(8,2718,SHIFTED,DRAWER)
    # Train once, never fit to test (nominal or shifted).
    fits={m:calibrate(train.time,train.observed_position,train.observed_force,DRAWER,method=m)
          for m in ("pointwise","weak")}
    # Give the derivative baseline a fair validation-selected smoothing window.
    # Selection uses measured validation position, not ground-truth parameters or test data.
    validation_scores={}
    for smoothing in (7,9,11,15,21,31):
        try:
            candidate=calibrate(train.time,train.observed_position,train.observed_force,DRAWER,
                method="pointwise",smooth=smoothing)
            vpred=replay(validation.time,validation.observed_force,validation.initial,candidate.params,DRAWER)
            validation_scores[smoothing]=(float(np.sqrt(np.mean((vpred[...,0]-validation.observed_position)**2))),candidate)
        except ExcitationError:
            continue
    if not validation_scores: raise RuntimeError("all validation baseline candidates failed")
    best=min(validation_scores,key=lambda w:validation_scores[w][0])
    fits["pointwise_tuned"]=validation_scores[best][1]
    params={"nominal":NOMINAL,**{m:fit.params for m,fit in fits.items()}}
    result={"truth":TRUTH.as_array().tolist(),"shifted_truth":SHIFTED.as_array().tolist(),
        "parameter_order":["mass_kg","viscous_N_s_per_m","coulomb_N","spring_N_per_m","stop_N_per_m"],
        "recordings":{"train":10,"validation":4,"test":8,"shifted_test":8,"seeds":[317,9013,1319,2718],"duration_s":4,"sample_s":.01,
        "position_noise_sd_m":.0015,"force_noise_sd_N":.08,"initial_state":"Exact initial position/velocity assumed available for replay"},
        "pointwise_selection":{"candidate_smoothing_samples":[7,9,11,15,21,31],
           "validation_noisy_position_rmse_m":{str(w):v[0] for w,v in validation_scores.items()},
           "selected_smoothing_samples":best},
        "estimators":{},"test":{},"shifted_test":{}}
    preds={}
    for m,p in params.items():
        result["estimators"][m]={"params":p.as_array().tolist(),
          "relative_parameter_errors":(abs(p.as_array()-TRUTH.as_array())/TRUTH.as_array()).tolist()}
        if m in fits:
            result["estimators"][m].update(rank=fits[m].rank,scaled_condition=fits[m].condition,
                regression_rows=fits[m].rows,regression_rmse=fits[m].regression_rmse,
                regression_rmse_units="N s" if m=="weak" else "N")
        preds[m]=replay(test.time,test.observed_force,test.initial,p,DRAWER)
        result["test"][m]=evaluate(test,preds[m],DRAWER)
        pred_shift=replay(shifted.time,shifted.observed_force,shifted.initial,p,DRAWER)
        result["shifted_test"][m]=evaluate(shifted,pred_shift,DRAWER)
    # Bootstrap entire training recordings instead of treating overlapping windows
    # as independent observations. Conditional uncertainty for this synthetic model.
    rng=np.random.default_rng(5483)
    draws=[]; failed=0
    for _ in range(100):
        index=rng.integers(0,len(train.state),len(train.state))
        try:
            b=calibrate(train.time,train.observed_position[index],train.observed_force[index],DRAWER)
            draws.append(b.params.as_array())
        except ExcitationError:
            failed+=1
    result["trajectory_bootstrap"]={"seed":5483,"attempted":100,"successful":len(draws),"failed":failed,
        "percentiles_2_5_50_97_5":np.percentile(draws,[2.5,50,97.5],axis=0).tolist() if draws else None,
        "warning":"Conditional on assumed model and synthetic training distribution; not a validated coverage guarantee."}
    # Noise stress uses the same underlying training trajectories and synthetic force sensor.
    # Neither held-out set is involved. Report five fixed seeds at each noise level.
    stress={}
    for noise in (.0005,.0015,.004,.008):
        norms={m:[] for m in ("pointwise","weak")}
        for seed in range(898,903):
            noise_rng=np.random.default_rng(seed)
            obs=train.state[...,0]+noise_rng.normal(0,noise,train.observed_position.shape)
            force=train.force+noise_rng.normal(0,.08,train.force.shape)
            for m in norms:
                try:
                    fit=calibrate(train.time,obs,force,DRAWER,method=m)
                    rel=abs(fit.params.as_array()-TRUTH.as_array())/TRUTH.as_array()
                    norms[m].append(float(np.mean(rel)))
                except ExcitationError:
                    norms[m].append(None)
        stress[str(noise)]={m:{"mean_relative_parameter_error_draws":v,
            "median_relative_error":float(np.median([x for x in v if x is not None])) if any(x is not None for x in v) else None,
            "failed":sum(x is None for x in v)} for m,v in norms.items()}
    result["noise_stress"]=stress
    # Separate numerical verification: replay exact parameters and clean sampled forces.
    # Remaining discrepancy includes force interpolation as well as integrator truncation.
    clean={}
    for step in (.02,.008,.004,.002):
        clean[str(step)]=evaluate(test,replay(test.time,test.force,test.initial,TRUTH,DRAWER,max_step=step),DRAWER)
    result["reference_replay_clean_force"]=clean
    # Separate exact sampled-input reference from original continuous force.
    train_sampled=sampled_reference(train.time,train.force,train.initial,TRUTH,DRAWER)
    test_sampled=sampled_reference(test.time,test.force,test.initial,TRUTH,DRAWER)
    result["input_sampling_gap"]={}
    for tag,data,sampled in (("train",train,train_sampled),("test",test,test_sampled)):
        actual=replay(data.time,data.force,data.initial,TRUTH,DRAWER,max_step=.001)
        result["input_sampling_gap"][tag]={
            "continuous_vs_sampled_reference_rmse_m":float(np.sqrt(np.mean((data.state[...,0]-sampled[...,0])**2))),
            "rk4_vs_sampled_reference_rmse_m":float(np.sqrt(np.mean((actual[...,0]-sampled[...,0])**2))),
            "max_individual_continuous_vs_sampled_rmse_m":float(np.max(np.sqrt(np.mean((data.state[...,0]-sampled[...,0])**2,axis=1))))}
    (out/"benchmark.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    if make_plots: plot(out,test,preds,result)
    return result

def plot(out,test,preds,result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    colors={"nominal":"#9A6F51","pointwise":"#B8A7D3","pointwise_tuned":"#624C91","weak":"#087F8C"}
    # Preregistered demonstration: first held-out trajectory, not best example.
    fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True,constrained_layout=True)
    ax[0].plot(test.time,test.state[0,:,0],color="black",label="Reference (DOP853)",lw=2)
    ax[0].scatter(test.time[::4],test.observed_position[0,::4],s=4,c="gray",alpha=.5,label="Noisy records")
    for m,p in preds.items(): ax[0].plot(test.time,p[0,:,0],label=m,color=colors[m],lw=1.2)
    for limit in (DRAWER.lower,DRAWER.upper): ax[0].axhline(limit,color="gray",ls=":",lw=.8)
    ax[0].set_ylabel("Drawer position (m)"); ax[0].legend(ncol=2,fontsize=9)
    for m,p in preds.items(): ax[1].plot(test.time,1000*(p[0,:,0]-test.state[0,:,0]),label=m,color=colors[m])
    ax[1].set_ylabel("Position error (mm)");ax[1].set_xlabel("Time (s)")
    fig.suptitle("Held-out trajectory 1 of 8 • same recorded input, no refitting",fontweight="bold")
    fig.savefig(out/"replay.png",dpi=160);plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    x=np.arange(5); width=.19
    for j,(m,p) in enumerate(result["estimators"].items()):
        ax[0].bar(x+(j-1.5)*width,100*np.array(p["relative_parameter_errors"]),width,label=m,color=colors[m])
    ax[0].set_xticks(x,["Mass","Viscous","Coulomb","Spring","Stop"],rotation=28)
    ax[0].set_ylabel("Relative parameter error (%)");ax[0].legend(fontsize=8)
    for j,(m,d) in enumerate(result["test"].items()):
        vals=[d["position_rmse_m"]*1000,result["shifted_test"][m]["position_rmse_m"]*1000]
        rect=ax[1].bar(np.arange(2)+(j-1.5)*width,vals,width,label=m,color=colors[m])
        ax[1].bar_label(rect,fmt="%.1f",fontsize=8,padding=2)
    ax[1].set_xticks([0,1],["Held-out nominal","Changed load/friction"])
    ax[1].set_ylabel("Replay position RMSE (mm)");ax[1].legend(fontsize=8)
    fig.suptitle("Physical parameter recovery and replay under shift",fontweight="bold")
    fig.savefig(out/"calibration.png",dpi=160);plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",default="results")
    p.add_argument("--no-plots",action="store_true")
    a=p.parse_args()
    result=run(a.out,not a.no_plots)
    print(json.dumps({"estimators":result["estimators"],"test":result["test"],"shifted_test":result["shifted_test"]},indent=2))

if __name__=="__main__":
    main()
