"""Deterministic synthetic observations; a separately coded DOP853 reference."""
from dataclasses import dataclass
import numpy as np
from scipy.integrate import solve_ivp
from .model import Drawer, Parameters

@dataclass(frozen=True)
class Dataset:
    time: np.ndarray
    force: np.ndarray
    observed_force: np.ndarray
    state: np.ndarray
    observed_position: np.ndarray
    initial: np.ndarray

def dataset(n,seed,params,drawer=Drawer(),sigma_pos=.0015,sigma_force=.08,duration=4,dt=.01):
    if not isinstance(n,(int,np.integer)) or n<1 or dt<=0 or duration<=0 or sigma_pos<0 or sigma_force<0:
        raise ValueError("invalid synthetic recording configuration")
    t=np.arange(int(round(duration/dt))+1)*dt
    if not np.isclose(t[-1],duration):
        raise ValueError("duration must be an integer multiple of dt")
    rng=np.random.default_rng(seed)
    f=[]; y=[]; initials=[]
    m,b,c,k,s=params.as_array()
    for trial in range(n):
        # Broad, bidirectional open-loop forces and distinct initial states.
        q0=rng.uniform(.035,.34); v0=rng.uniform(-.10,.10)
        amp=rng.uniform(8,14,3)
        freq=rng.uniform(.25,2.0,3)
        phase=rng.uniform(-np.pi,np.pi,3)
        offset=rng.uniform(-2,3)
        def applied(z):
            return offset+sum(A*np.sin(2*np.pi*omega*z+ph) for A,omega,ph in zip(amp,freq,phase))
        def rhs(z,state):
            q,v=state
            # Independently implemented model; never calls model._rhs or replay.
            lift=s*(q-drawer.upper) if q>drawer.upper else (s*(q-drawer.lower) if q<drawer.lower else 0.)
            acc=(applied(z)-b*v-c*np.tanh(v/drawer.vscale)-k*q-lift)/m
            return [v,acc]
        sol=solve_ivp(rhs,(0,duration),(q0,v0),method="DOP853",t_eval=t,
                      rtol=3e-10,atol=3e-12,max_step=.01)
        if not sol.success or sol.y.shape[1]!=len(t):
            raise RuntimeError("reference integration failed")
        y.append(sol.y.T); f.append(applied(t)); initials.append((q0,v0))
    y=np.asarray(y); f=np.asarray(f)
    return Dataset(t,f,f+rng.normal(0,sigma_force,f.shape),y,
                   y[...,0]+rng.normal(0,sigma_pos,y.shape[:2]),np.asarray(initials))

def sampled_reference(t,force,initial,params,drawer=Drawer()):
    """Independent DOP853 replay of the *same sampled input* as RK4.

    Using np.interp independently isolates numerical integration error from the
    continuous versus sampled-force gap. Intended for verification, not inference.
    """
    t=np.asarray(t,float); force=np.atleast_2d(force); initial=np.atleast_2d(initial)
    if t.ndim!=1 or len(t)<2 or np.any(np.diff(t)<=0) or force.shape!=(len(initial),len(t)) or initial.shape[1]!=2 or not all(np.isfinite(x).all() for x in (t,force,initial)):
        raise ValueError("invalid sampled reference input")
    m,b,c,k,s=params.as_array(); out=[]
    for f,y0 in zip(force,initial):
        def rhs(z,state):
            q,v=state
            restoring=s*(q-drawer.upper) if q>drawer.upper else (s*(q-drawer.lower) if q<drawer.lower else 0.)
            return [v,(np.interp(z,t,f)-b*v-c*np.tanh(v/drawer.vscale)-k*q-restoring)/m]
        sol=solve_ivp(rhs,(t[0],t[-1]),y0,method="DOP853",t_eval=t,rtol=5e-11,atol=5e-13,max_step=.004)
        if not sol.success or sol.y.shape[1]!=len(t):
            raise RuntimeError("sampled reference integration failed")
        out.append(sol.y.T)
    return np.asarray(out)
