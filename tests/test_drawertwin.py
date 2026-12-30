import unittest
import numpy as np
from drawertwin import Drawer,Parameters,replay,energy,contact_events,calibrate,ExcitationError
from drawertwin.model import _rhs
from drawertwin.metrics import event_metrics,evaluate
from drawertwin.synthetic import dataset, sampled_reference

class ModelTests(unittest.TestCase):
    def test_invalid_parameters_and_limits(self):
        for p in [(0,1,1,1,1),(1,-1,1,1,1),(1,1,1,np.nan,1)]:
            with self.assertRaises(ValueError): Parameters(*p)
        with self.assertRaises(ValueError): Drawer(1,0)

    def test_displacement_and_signed_stop(self):
        d=Drawer(); q=np.array([-.02,.15,.40])
        np.testing.assert_allclose(d.displacement(q),[-.02,0,.02])
        p=Parameters(2,0,0,0,1200)
        a=_rhs(np.stack([q,np.zeros(3)],axis=-1),np.zeros(3),p,d)[:,1]
        np.testing.assert_allclose(a,[12,0,-12])

    def test_constant_force_exact_solution(self):
        t=np.linspace(0,1,51); p=Parameters(2,0,0,0,0)
        z=replay(t,np.full_like(t,.1),[.1,.05],p)
        np.testing.assert_allclose(z[:,0],.1+.05*t+.025*t*t,atol=1e-12)
        np.testing.assert_allclose(z[:,1],.05+.05*t,atol=1e-12)

    def test_unforced_dissipative_energy_decreases(self):
        t=np.linspace(0,2,201)
        p=Parameters(2.5,4.2,2,5.5,1200)
        out=replay(t,np.zeros_like(t),[.39,.15],p,max_step=.001)
        e=energy(out,p)
        self.assertLess(e[-1],e[0])
        self.assertLess(np.max(np.diff(e)),1e-7)

    def test_batch_and_reset(self):
        t=np.linspace(0,.5,101); p=Parameters(2,4,1,5,800)
        f=np.array([np.sin(t),np.cos(t)])
        initial=np.array([[.2,0],[.1,.02]])
        out=replay(t,f,initial,p)
        np.testing.assert_array_equal(out[:,0],initial)
        for i in range(2):
            np.testing.assert_allclose(out[i],replay(t,f[i],initial[i],p))
        np.testing.assert_array_equal(out,replay(t,f,initial,p))

    def test_invalid_inputs(self):
        p=Parameters(2,4,1,5,800)
        for times,force in (([0,0],[1,1]),([0,1],[0,np.nan]),([0,1],[1])):
            with self.assertRaises(ValueError): replay(times,force,[.2,0],p)
        with self.assertRaises(ValueError): replay([0,1],[0,1],[.2,0],p,max_step=0)

    def test_harmonic_solution(self):
        t=np.linspace(0,1.1,111); p=Parameters(2,0,0,8,0)
        z=replay(t,np.zeros_like(t),[.12,0],p,max_step=.004)
        np.testing.assert_allclose(z[:,0],.12*np.cos(2*t),atol=5e-10)

class IdentificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=Parameters(2.5,4.2,2,5.5,1200)
        cls.d=dataset(5,317,cls.p,sigma_pos=.0015,sigma_force=.08,duration=4)

    def test_known_parameters_replay_against_independent_reference(self):
        d=self.d
        # Same sampled forcing in both integrators; continuous forcing is a
        # separate input-discretization experiment, not an integrator error.
        ref=sampled_reference(d.time,d.force,d.initial,self.p)
        z=replay(d.time,d.force,d.initial,self.p,max_step=.001)
        self.assertLess(np.sqrt(np.mean((z[:,:,0]-ref[:,:,0])**2)),.0005)
        self.assertGreater(np.sqrt(np.mean((ref[:,:,0]-d.state[:,:,0])**2)),0)

    def test_weak_fit_recovers_physical_parameters(self):
        d=self.d
        f=calibrate(d.time,d.observed_position,d.observed_force,method="weak")
        self.assertEqual(f.rank,5)
        self.assertLess(f.condition,20)
        self.assertLess(np.max(abs(f.params.as_array()-self.p.as_array())/self.p.as_array()),.12)

    def test_weak_fit_outperforms_pointwise_on_train_parameter_recovery(self):
        d=self.d
        a=calibrate(d.time,d.observed_position,d.observed_force,method="pointwise")
        b=calibrate(d.time,d.observed_position,d.observed_force,method="weak")
        e=lambda fit: np.mean(abs(fit.params.as_array()-self.p.as_array())/self.p.as_array())
        self.assertLess(e(b),e(a))

    def test_rank_deficient_no_contact(self):
        t=np.linspace(0,1,101)
        q=.15+.01*np.sin(5*t); f=np.cos(t)
        for method in ("pointwise","weak"):
            with self.assertRaises(ExcitationError): calibrate(t,q,f,method=method)

    def test_invalid_calibration_times(self):
        t=np.linspace(0,1,101); t[10]+=.001
        q=.15+np.sin(t)*.01
        with self.assertRaises(ValueError): calibrate(t,q,np.cos(t))

    def test_invalid_windows_methods(self):
        d=self.d
        for kw in ({"smooth":4},{"window":20},{"stride":0},{"method":"other"}):
            with self.assertRaises(ValueError):
                calibrate(d.time,d.observed_position,d.observed_force,**kw)

    def test_synthetic_reproducibility(self):
        # Tiny independent reference integrations with identical random seed.
        a=dataset(1,19,self.p,duration=.2)
        b=dataset(1,19,self.p,duration=.2)
        np.testing.assert_array_equal(a.observed_position,b.observed_position)
        np.testing.assert_array_equal(a.observed_force,b.observed_force)

class EventTests(unittest.TestCase):
    def test_contact_threshold_and_enter_exit(self):
        t=np.arange(6,dtype=float)
        q=[0,-.003,-.004,0,.385,.2]
        self.assertEqual(contact_events(t,q),[("lower",1.),("upper",4.)])

    def test_contact_match_is_ordered_and_optimal_count(self):
        # Nearest-greedy would consume the later predicted event for the first truth.
        r=[("upper",.1),("upper",.2)]
        p=[("upper",.04),("upper",.13)]
        tp,miss,fp,err=event_metrics(r,p,.08)
        self.assertEqual((tp,miss,fp),(2,0,0))
        np.testing.assert_allclose(sorted(err),[.06,.07])

    def test_side_and_tolerance(self):
        tp,miss,fp,err=event_metrics([("upper",1),("lower",2)],[("lower",1),("lower",2.09)],.08)
        self.assertEqual((tp,miss,fp,err),(0,2,2,[]))

if __name__=="__main__": unittest.main()
