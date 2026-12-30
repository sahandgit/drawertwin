# DrawerTwin

**A force–motion calibration and replay laboratory for an instrumented sliding drawer.**

DrawerTwin is an **AI-assisted personal portfolio engineering prototype** for scientific software and robotics simulation. It solves a small but real industrial modeling problem: estimating drawer inertia, friction, return resistance and compliant end-stop stiffness from synchronized sampled force and position, then checking whether the fitted model reproduces unseen action sequences and travel-limit contact timing. All observations are synthetic. No physical robot was tested, no real-to-sim validation is claimed, and this is not a controller or safety-certified simulator.

![Held-out trajectory and position errors](results/replay.png)

## Why this problem?

A reproducible example of a job-relevant simulation skill: Mecka's Toronto [Robotics Simulation Engineer, Real-to-Sim](https://jobs.ashbyhq.com/mecka.ai/8a5af5c9-ac3a-4d90-b673-74f1032b5548) employer posting (checked Dec 30, 2026) describes calibrating articulated objects such as drawers with measured motion and force and replaying identical tasks to diagnose simulation mismatches. This project exercises that idea in a deliberately simple one-axis model, not their proprietary stack or data. It demonstrates system identification, numerical verification and diagnostic tooling; it does not substitute for shipped robotics simulations, an industrial physics engine or hardware experience.

## What is implemented?

- An independently coded, high-accuracy SciPy DOP853 observation generator and a batched explicit RK4 sampled-input simulator.
- Bounded physical parameter recovery: positive mass, nonnegative viscous drag, smoothed Coulomb friction, return spring and end-stop stiffness.
- Weak-form position/force regression using integration by parts to avoid a pointwise estimated acceleration, compared against a pointwise smoothed-derivative fit and a validation-tuned derivative baseline.
- Rank/normalized condition gate that refuses non-exciting recordings, particularly recordings with no end-stop motion.
- Held-out replay metrics (position/velocity RMSE, 95th-percentile absolute position error, ordered contact-event precision/recall/F1), deterministic reset, passive-energy checks, independent same-input reference comparison and a shifted-load failure case.
- Whole-recording bootstrap intervals, a controlled measurement-noise sweep, reproducible JSON and two plots.
- A CSV ingestion/calibration command with strict schema and common-time-grid checks. No remote services required.

## Reproduce

Python 3.11 or 3.12. The recorded runs use NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps .
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python -m drawertwin.benchmark --out results
```

No proprietary data or download is required. The benchmark creates 30 distinct synthetic trajectories (10 train, 4 validation, 8 held-out nominal, 8 shifted), from fixed seeds. See [DESIGN.md](DESIGN.md) for equations, exact experiment configuration, estimator design, units, limitations and literature positioning.

To calibrate synchronized CSV recordings of your own or test the ingestion pipeline with synthetic measurements:

```bash
python examples/demo_csv.py demo.csv
drawertwin-calibrate demo.csv --lower 0 --upper .38 --out fit.json
```

The CSV must contain `recording_id,time_s,force_N,position_m` columns with each independent recording sharing the same relative uniform time grid. A position sensor timebase and force synchronization must be verified before ingestion. The demo is generated from the same modeled physics, not hardware. Input CSV is never transmitted.

## Measured results

See [results/benchmark.json](results/benchmark.json) for the complete deterministic numerical run. All fitting was on the training set, with the derivative smoothing window selected only by the separate validation set. The shifted data is not used for fitting or selection.

![Parameter recovery and shifted replay comparison](results/calibration.png)

| Model | Nominal held-out position RMSE | Contact matched / missed / false | Contact F1 | Shifted position RMSE | Shifted contact F1 |
|---|---:|---:|---:|---:|---:|
| Uncalibrated nominal | 152.90 mm | 25 / 27 / 50 | 0.394 | 168.34 mm | 0.154 |
| Pointwise fixed (15 samples) | 73.17 mm | 45 / 7 / 15 | 0.804 | 120.02 mm | 0.300 |
| Pointwise validation-selected (9 samples) | 74.42 mm | 41 / 11 / 17 | 0.745 | 118.48 mm | 0.278 |
| Weak-form fixed | 25.43 mm | 51 / 1 / 2 | 0.971 | 109.73 mm | 0.231 |

Weak-form estimates: mass 2.4773 kg, viscous 4.2165 N·s/m, Coulomb 2.0193 N, return spring 5.5334 N/m, stop stiffness 1206.78 N/m. Maximum relative coefficient error 0.96%; rank 5, scaled condition 4.32.

Held-out position RMSE is 65.8% below the validation-selected pointwise comparator in this synthetic experiment. Tuning did not beat fixed-pointwise on held-out contact F1. No universal superiority claim.

The 100 trajectory bootstrap resamples yielded 100/100 usable estimates. The conditional percentile interval for mass is [2.4717, 2.4824] kg; it excludes the true 2.5 kg, illustrating bias. It is not calibrated coverage.

Input sampling matters: independent continuous-force vs sampled-force DOP853 replay differs by 9.36 mm (train), despite RK4 vs independent DOP853 on the same sampled force differing by only 0.070 mm. On the held-out set the respective gaps are 0.677 mm and 0.007 mm. Halving RK4's internal step cannot remove the error inherent to force sampling.

**Failure case:** at shifted load/friction weak-form replay has about 110 mm position RMSE and only 0.231 contact F1; the fixed pointwise method is better on shifted contact F1. Neither is reliable under shift without recalibration. All results are synthetic and conditional on model assumptions.

Twenty local tests passed, including exact solutions, independent same-sampled-input verification, dissipation, batch reset, rank-deficient rejection and CSV ingestion.

## Project layout

- `model.py`: mass/friction/stop dynamics, batch replay and event detection
- `identify.py`: bounded weak-form and pointwise estimators, excitation gate
- `synthetic.py`: independently implemented DOP853 synthetic reference, same-sampled-force reference
- `metrics.py`: ordered contact matching and trajectory error metrics
- `benchmark.py`: locked splits, reference checks, noise experiments, bootstrap, plots
- `csvio.py`: calibration CLI for synchronized measurement CSV
- `tests/`: independent numerical and algebraic checks, failure-mode tests and CSV workflow

## Scope and next experiments

The model deliberately omits 3D geometry, stick-slip hysteresis, backlash, contact damping, compliance in the handle, force sensor delay, joint limit identification and unmodeled coupling. The illustrative compliant stop and aggressive synthetic inputs permit several-centimeter end-stop excursions, so this is not a realistic hard-stop or safety-limit model. Travel limits and the friction smoothing scale are known; all five other coefficients are fitted. The reference uses the same idealized physical model with a different implementation and integrator. This is therefore an inverse-crime synthetic recovery benchmark, not hardware evidence. The initial state for replay is assumed exact; real velocity estimation and state uncertainty are additional tasks.

A fit under a different load/friction fails to reproduce many contacts. Do not transfer the nominal fit blindly: collect independent calibrated sensor measurements after changes and validate task replay before deployment. A hardware study and comparison against MuJoCo/Isaac would be necessary before claiming broader robotics relevance or accuracy.

MIT license. Source and data generation are original implementations of established modeling ideas, with AI assistance acknowledged; no scientific novelty or prior employer work is claimed.
