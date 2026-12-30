# Model, estimator and experimental design

## Physical model

The drawer state is position q (m) and velocity v (m/s). The applied, measured force is F (N). For known rigid travel-limit coordinates L,U and known smoothing velocity v0 = 0.025 m/s, define h(q) = max(q-U,0) − max(L-q,0).

The model is

```text
q' = v
m v' = F(t) − b v − c tanh(v/v0) − k q − s h(q)
```

with mass m>0 (kg), viscous b≥0 (N s/m), Coulomb c≥0 (N), return stiffness k≥0 (N/m), contact stiffness s≥0 (N/m). A linear compliant stop is a surrogate for a physical end stop; it permits finite displacement beyond the nominal travel limits and does not model restitution or static sticking. The intentionally soft stop and aggressive synthetic excitation yield large travel-limit excursions (several centimeters in the illustrated trajectory), so these values are not realistic hard-stop constraints or hardware specifications. The event benchmark is illustrative, not evidence of acceptable contact penetration. The spring references q=0. The force law is odd in v and dissipative.

Energy

```text
E = (m/2) v² + (k/2) q² + (s/2) h(q)²
dE/dt = F v − b v² − c v tanh(v/v0)
```

so when F=0, the energy cannot grow in the continuous model. The numerical test checks this within an absolute tolerance.

## Weak-form estimation

At uniformly sampled times, the acceleration is ordinarily computed by twice differentiating noisy positions. This amplifies noise and smooths genuine acceleration transients near stops. Instead let t0 be the start of a window of width T, and use the compact-on-window test function phi = sin²(pi*(t−t0)/T), zero outside. Both phi and phi' vanish at t0 and t0+T. Integrating the force equation against phi twice by parts for the inertia term and once for damping gives a linear scalar equation:

```text
m ∫ q phi'' − b ∫ q phi' + c ∫ tanh(v/v0) phi + k ∫ q phi + s ∫ h(q) phi = ∫ F phi
```

Here phi'=(pi/T)sin(2*pi*(t−t0)/T), phi''=2*(pi/T)²cos(2*pi*(t−t0)/T).
Trapezoidal quadrature is applied to a 41-sample window with a 10-sample stride, so windows overlap and are not independent. Raw position is used for linear acceleration, damping and spring moments. A third-order Savitzky–Golay filter of 15 samples estimates velocity and reduces noise entering the nonlinear friction and stop terms. This still has errors-in-variables bias; it does not eliminate differentiation from the Coulomb term.

The pointwise baseline uses the same physical-bound least-squares model, all smoothed regressors, and a Savitzky–Golay pointwise acceleration (dropping half-window samples at each edge). In addition to the fixed 15-sample baseline, a derivative model chooses its smoothing width from [7,9,11,15,21,31] by minimum noisy position replay RMSE on four **separate** validation trajectories.

Columns are divided by Euclidean norms to avoid unit-based scale disparities; rank is checked and the normalized condition number must be ≤300. If a regressor has norm ≤1e-11, all five parameters are not observable on the recordings, and calibration refuses to fit them. This is a numerical excitation check, not proof of global identifiability or confidence. Solve nonnegative least squares in scaled coordinates, enforce m≥1e-6 kg, then unscale. Regression residual units differ for the two estimators (N or N·s) and are not directly comparable.

## Experiments and data provenance

All recordings are synthetic, generated in `synthetic.py` from independent DOP853 integration with analytic applied input, relative tolerance 3e-10, absolute tolerance 3e-12, max step 0.01 s. Each input is a sum of three sinusoids (frequencies independently uniform 0.25–2 Hz; amplitudes 8–14 N; phases uniform −pi–pi) plus a −2 to +3 N offset. Initial q is uniformly sampled between 0.035 and 0.34 m, initial v between −0.10 and 0.10 m/s. Travel limits are L=0, U=0.38 m. Every trajectory is sampled at 100 Hz for 4 s (401 samples).

| Split | Count | PRNG seed | Truth (mass, viscous, Coulomb, return spring, stop) |
|---|---:|---:|---|
| Train | 10 | 317 | (2.5, 4.2, 2.0, 5.5, 1200) |
| Baseline validation | 4 | 9013 | same as train |
| Test | 8 | 1319 | same as train |
| Shifted test | 8 | 2718 | (3.5, 6.0, 2.8, 5.5, 1200) |

Independent zero-mean Gaussian sensor noise has position standard deviation 0.0015 m and force standard deviation 0.08 N. All model replays start from the exact initial state and use the **same sampled noisy input** with piecewise-linear interpolation and RK4 max internal step 0.004 s. The nominal baseline uses intentionally different parameters (2.0, 2.5, 1.2, 3, 700). The numerical benchmark separates:

1. RK4 fitted replay against clean analytic-input DOP853 state recordings.
2. RK4 truth-parameter replay with clean sampled force for various internal time steps.
3. Independent DOP853 using the *same sampled input* (separately coded, using np.interp, rtol=5e-11, atol=5e-13, max step 0.004 s) vs RK4, and continuous-input vs sampled-input DOP853 gaps. This prevents sampled-input discrepancies from being misreported as numerical integration errors.

The full holdout position RMSE pools all trajectories and time samples; contact events are sampled entries above U+1 mm or below L−1 mm. Per-side ordered dynamic programming maximizes one-to-one matches within ±0.08 s and minimizes total timing error among maximum-count matches. These are tolerance-based diagnostics, not ground-truth physical impact timestamps.

### Robustness

100 nonparametric resamples of entire training trajectories (seed 5483) preserve within-recording dependence and report conditional 2.5, 50, and 97.5 percentiles. They are not validated confidence guarantees over hardware or structural model error. Noise stress reuses the same underlying training states, generating five independent realizations (seeds 898–902) for each fixed noise scale 0.5, 1.5, 4 and 8 mm. Report median mean relative parameter errors and failures (no holdout used in this analysis).

## Literature positioning

Weak-form parameter estimation and acceleration-free identification are established techniques. The specific implementation here is a small didactic engineering adaptation, not a claim of research novelty.

- M. Gautier and W. Khalil, “On the identification of the inertial parameters of robots,” IEEE CDC (1988), [paper](https://coecsl.ece.illinois.edu/ME446/Labs/GAUTIER_KHALIL.pdf). Acceleration-free, energy-based dynamic identification.
- M. Gautier, “Numerical calculation of the base inertial parameters of robots,” Journal of Robotic Systems (1991), [DOI 10.1002/rob.4620080405](https://doi.org/10.1002/rob.4620080405). Rank/conditioning and base inertial parameters.
- D. M. Bortz, D. A. Messenger, V. Dukic, “Direct Estimation of Parameters in ODE Models Using WENDy,” Bulletin of Mathematical Biology 85, 110 (2023), [DOI 10.1007/s11538-023-01208-6](https://doi.org/10.1007/s11538-023-01208-6). Weak-form nonlinear ODE estimation with errors-in-variables/IRLS and richer test functions. This prototype does **not** implement WENDy's statistically corrected estimator.
- [SciPy DOP853 manual](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html), independent high-order reference.

## Limitations and extension plan

1. Measure force and synchronized position for a real compliant drawer, estimate time lag and velocity, identify model class by residual analysis, and hold out whole trajectories and load conditions.
2. Use physical stops and force bounds from verified hardware specifications, not synthetic values. Analyze uncertainty and stiction/kinetic friction; evaluate candidate dissipation models.
3. Compare model and measured contact timing through repeated low-risk tasks; use a vetted industry physics engine rather than treating a one-DOF model as a general-purpose simulator.
4. Ground calibration uncertainty in a real repeatability study. Report poor excitation, input sampling error, shift-related degradation and unmet validation requirements rather than making automatic safety claims.

Only synthetic data was used. No hardware, robot, controller, third-party datasets, or production system access is required or demonstrated.
