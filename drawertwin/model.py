"""One-axis drawer dynamics with dissipative friction and compliant travel limits."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Drawer:
    lower: float = 0.0
    upper: float = 0.38
    vscale: float = 0.025

    def __post_init__(self):
        if not np.isfinite([self.lower,self.upper,self.vscale]).all() or not self.lower < self.upper or self.vscale <= 0:
            raise ValueError("invalid travel limits or friction smoothing speed")

    def displacement(self,q):
        q=np.asarray(q)
        return np.maximum(q-self.upper,0.0)-np.maximum(self.lower-q,0.0)

@dataclass(frozen=True)
class Parameters:
    mass: float
    viscous: float
    coulomb: float
    spring: float
    stop: float

    def __post_init__(self):
        p=self.as_array()
        if not np.isfinite(p).all() or p[0]<=0 or np.any(p[1:]<0):
            raise ValueError("mass must be positive and remaining parameters nonnegative")

    def as_array(self):
        return np.array([self.mass,self.viscous,self.coulomb,self.spring,self.stop],dtype=float)

    @classmethod
    def from_array(cls,p):
        return cls(*map(float,p))

def energy(state,params,drawer=Drawer()):
    """Kinetic + return spring + end-stop potential, in joules."""
    state=np.asarray(state,float)
    q,v=state[...,0],state[...,1]
    return .5*params.mass*v*v+.5*params.spring*q*q+.5*params.stop*drawer.displacement(q)**2

def _rhs(state,force,params,drawer):
    q,v=state[...,0],state[...,1]
    m,b,c,k,s=params.as_array()
    a=(force-b*v-c*np.tanh(v/drawer.vscale)-k*q-s*drawer.displacement(q))/m
    return np.stack([v,a],axis=-1)

def replay(t,force,initial,params,drawer=Drawer(),max_step=.004):
    """Fixed-step RK4; sampled force is linearly interpolated, no control policy.
    A batch of forces and initial conditions is accepted, with shared sample times.
    """
    t=np.asarray(t,float); force=np.asarray(force,float); initial=np.asarray(initial,float)
    single=force.ndim==1
    if single: force=force[None,:]; initial=initial[None,:]
    if (t.ndim!=1 or len(t)<2 or np.any(np.diff(t)<=0)
        or force.ndim!=2 or force.shape[1]!=len(t) or initial.shape!=(len(force),2)
        or not np.isfinite(t).all() or not np.isfinite(force).all() or not np.isfinite(initial).all()
        or not np.isfinite(max_step) or max_step<=0):
        raise ValueError("invalid times, sampled forces, initial conditions or max_step")
    y=initial.copy()
    out=np.empty((len(force),len(t),2)); out[:,0]=y
    for i,dt in enumerate(np.diff(t)):
        n=int(np.ceil(dt/max_step)); h=dt/n
        f0,f1=force[:,i],force[:,i+1]
        for j in range(n):
            a=f0+(j/n)*(f1-f0)
            b=f0+((j+.5)/n)*(f1-f0)
            c=f0+((j+1)/n)*(f1-f0)
            k1=_rhs(y,a,params,drawer)
            k2=_rhs(y+.5*h*k1,b,params,drawer)
            k3=_rhs(y+.5*h*k2,b,params,drawer)
            k4=_rhs(y+h*k3,c,params,drawer)
            y=y+h*(k1+2*k2+2*k3+k4)/6
        if not np.isfinite(y).all():
            raise FloatingPointError("nonfinite state in replay")
        out[:,i+1]=y
    return out[0] if single else out

def contact_events(t,position,drawer=Drawer(),threshold=.001):
    """Thresholded entries into compliant limits.
    Output list of (side, sample time). An initial contact counts at t[0].
    """
    t=np.asarray(t,float); q=np.asarray(position,float)
    if t.ndim!=1 or q.shape!=t.shape or not len(t) or np.any(np.diff(t)<=0) or not np.isfinite(t).all() or not np.isfinite(q).all() or not np.isfinite(threshold) or threshold<0:
        raise ValueError("invalid times, positions or threshold")
    code=np.where(q>drawer.upper+threshold,1,np.where(q<drawer.lower-threshold,-1,0))
    enter=(code!=0)&(code!=np.r_[0,code[:-1]])
    return [(("upper" if code[i]>0 else "lower"),float(t[i])) for i in np.flatnonzero(enter)]
