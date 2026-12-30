"""Physically bounded weak-form system identification from sampled force and position."""
from dataclasses import dataclass
import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import lsq_linear
from scipy.integrate import trapezoid
from .model import Parameters, Drawer

class ExcitationError(ValueError):
    """Recordings cannot resolve all five physical coefficients reliably."""

@dataclass(frozen=True)
class Calibration:
    params: Parameters
    rank: int
    condition: float
    regression_rmse: float
    rows: int

def _arrays(t,positions,forces):
    t=np.asarray(t,float); q=np.atleast_2d(np.asarray(positions,float)); f=np.atleast_2d(np.asarray(forces,float))
    if t.ndim!=1 or len(t)<7 or q.shape!=f.shape or q.shape[1]!=len(t) or not len(q) or not all(np.isfinite(a).all() for a in (t,q,f)):
        raise ValueError("finite 1D time and matching position/force recordings required")
    dt=t[1]-t[0]
    if dt<=0 or not np.allclose(np.diff(t),dt,rtol=1e-6,atol=1e-10):
        raise ValueError("calibration requires uniformly sampled times")
    return t,q,f,dt

def _fit(X,y,condition_limit):
    if condition_limit<=1 or not np.isfinite(condition_limit):
        raise ValueError("condition_limit must be finite and >1")
    scales=np.linalg.norm(X,axis=0)
    if min(scales,default=0)<=1e-11:
        raise ExcitationError("a regressor is unobserved; vary motion in both directions and contact a travel limit")
    Z=X/scales
    singular=np.linalg.svd(Z,compute_uv=False)
    rank=int(np.linalg.matrix_rank(Z))
    cond=float(singular[0]/singular[-1]) if singular[-1]>0 else float("inf")
    if rank<5 or not np.isfinite(cond) or cond>condition_limit:
        raise ExcitationError(f"insufficient independent excitation (rank={rank}, condition={cond:.3g})")
    # Same nonnegative physical bounds for both estimators. Avoid zero mass.
    fit=lsq_linear(Z,y,bounds=(np.array([1e-6,0,0,0,0])*scales,np.full(5,np.inf)),
                   tol=1e-11)
    if not fit.success:
        raise RuntimeError(f"bounded fit failed: {fit.message}")
    p=fit.x/scales
    return Calibration(Parameters.from_array(p),rank,cond,float(np.sqrt(np.mean((X@p-y)**2))),len(y))

def calibrate(t,positions,forces,drawer=Drawer(),method="weak",smooth=15,window=41,stride=10,condition_limit=300):
    """Fit [mass, viscous, Coulomb, return spring, stop stiffness].

    'weak' integrates each 41-sample window against sin^2, moving the acceleration
    and viscous derivative onto the analytic test function.
    'pointwise' fits the same model using finite derivatives of smoothed positions.
    The smoothing and windows are fixed *before* generating train/test recordings.
    """
    t,q,f,dt=_arrays(t,positions,forces)
    if not isinstance(smooth,(int,np.integer)) or smooth<5 or smooth%2!=1 or smooth>len(t):
        raise ValueError("smooth must be odd, >=5, and <= recording length")
    if not isinstance(window,(int,np.integer)) or window<7 or window%2!=1 or window>len(t) or not isinstance(stride,(int,np.integer)) or stride<1:
        raise ValueError("window must be odd, >=7 and <= recording length; stride must be positive")
    # Smooth only terms needing q itself, velocity sign, or the contact distance.
    qs=savgol_filter(q,smooth,3,axis=1,mode="interp")
    v=savgol_filter(q,smooth,3,deriv=1,delta=dt,axis=1,mode="interp")
    stop=drawer.displacement(qs)
    friction=np.tanh(v/drawer.vscale)
    if method=="pointwise":
        a=savgol_filter(q,smooth,3,deriv=2,delta=dt,axis=1,mode="interp")
        ix=slice(smooth//2,-smooth//2)
        X=np.stack([a[:,ix],v[:,ix],friction[:,ix],qs[:,ix],stop[:,ix]],axis=-1).reshape(-1,5)
        return _fit(X,f[:,ix].ravel(),condition_limit)
    if method!="weak":
        raise ValueError("method must be 'weak' or 'pointwise'")
    # phi = sin^2(pi*t/T); phi(0)=phi(T)=phi'(0)=phi'(T)=0.
    # Integrate by parts twice for inertial term, once for viscous term.
    T=(window-1)*dt
    s=np.linspace(0,T,window)
    phi=np.sin(np.pi*s/T)**2
    dphi=(np.pi/T)*np.sin(2*np.pi*s/T)
    ddphi=2*(np.pi/T)**2*np.cos(2*np.pi*s/T)
    X=[]; y=[]
    for i in range(0,len(t)-window+1,stride):
        ix=slice(i,i+window)
        def integ(a,w): return trapezoid(a[:,ix]*w,dx=dt,axis=1)
        # Use unsmoothed position for linear inertia and damping moments;
        # smoothing only reduces noise entering nonlinear friction/contact.
        X.append(np.stack([integ(q,ddphi),-integ(q,dphi),integ(friction,phi),
                           integ(q,phi),integ(stop,phi)],axis=-1))
        y.append(integ(f,phi))
    return _fit(np.concatenate(X),np.concatenate(y),condition_limit)
