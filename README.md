# asym-dock: Visuomotor Planar Docking Assessment

## Overview

You are given a contact-rich tabletop manipulation task in MuJoCo (`asym_dock`). A force-limited cylindrical push-pin must slide and orient an asymmetric L-shaped rigid block into a 3-sided U-shaped dock pocket from a single oblique overhead RGB camera (`128x128` uint8) and 4D end-effector proprioception `(ee_x, ee_y, ee_vx, ee_vy)`.

An episode succeeds when all five conditions hold simultaneously for 10 consecutive control steps (`20 Hz`, horizon `200` steps):

1. Block centroid error `<= 0.025 m`
2. Wrapped yaw error `<= 12 deg`
3. Block linear speed `<= 0.02 m/s`
4. Block angular speed `<= 0.12 rad/s`
5. End-effector speed `<= 0.04 m/s`

## Budget, Tools, and Rules

- **Time:** Target 3 to 4 hours of focused work. Spend more only if you want to push performance further, and report your actual hours honestly.
- **Compute:** Up to `$100` in cloud GPU compute (reimbursed with receipts). Local hardware is also fine. Report hardware, wall-clock hours, and total cost in your writeup.
- **Tools:** You may use any libraries, pretrained weights, or AI coding assistants.
- **Privileged training is allowed:** During training, you may read any simulator state you want (for example, asymmetric actor-critic or privileged teacher to vision student distillation).
- **Test-time black-box wall:** At evaluation time, your policy runs inside an isolated container (`--network=none`) without `mujoco`, `dm_control`, or `gymnasium` installed. Your policy receives only `rgb` `(128, 128, 3)` `uint8` and `proprio` `(4,)` `float32`.

## Quickstart

```bash
uv sync
uv run python scripts/bench_env.py
uv run python starter_bc.py
uv run python eval.py --checkpoint checkpoints/starter_bc.pt
```

For headless Linux GPU instances, a verified EGL `Dockerfile` is included in the repo root (`MUJOCO_GL=egl`).

## Policy Interface and Latency Budget

Implement your test-time policy in `submission/policy.py`, exposing `load_policy(checkpoint_dir: str)` returning an object with:

- `reset() -> None`: clears any episodic state or history buffer at the start of each episode.
- `act(rgb: np.ndarray, proprio: np.ndarray) -> np.ndarray`: takes `rgb` `(128, 128, 3)` `uint8` and `proprio` `(4,)` `float32`, returns a `(2,)` `float32` velocity command in `[-1, 1]`.

Latency limits (measured after 5 warmup calls):

- **GPU:** `mean < 10 ms/step`, `p99 < 25 ms/step`, first-step `t=0 < 50 ms`
- **CPU:** `mean < 30 ms/step`, `p99 < 50 ms/step`

## Held-Out Evaluation

Your submitted checkpoint will be graded on 400 shuffled held-out seeds across four splits (100 seeds each):

1. **ID:** Unseen layouts, full orientation range, randomized sliding friction, hidden center-of-mass offset, and movable concave distractors with varying mass.
2. **OOD-Physics:** Wider sliding friction, larger center-of-mass shifts, wider block mass variation, and more movable distractors.
3. **OOD-Visual:** Unseen procedural tabletop textures, directional lighting shifts, unseen distractor colors, and camera pose and field-of-view jitter.
4. **OOD-Combined:** Simultaneous physics and visual shifts.

## Deliverables

Submit a zip or repository containing:

1. `submission/policy.py` and your checkpoint directory so `load_policy(checkpoint_dir)` runs out of the box with no simulator imports.
2. `fixed_env.py`: a cleaned version of `asym_dock/env.py` addressing any environment, reward, or evaluation issues you uncovered during your audit.
3. Your training and data scripts (reproducible via `uv`).
4. A concise 1 to 2 page report (`REPORT.md` or PDF) covering:
   - Your audit of the starter environment, dataset (`data/demos.npz`), and evaluation setup.
   - Architecture, training pipeline, and ablations with uncertainty estimates.
   - Failure analysis sliced across dynamics and visual shifts.
   - Dead ends, honest compute and cost accounting, and what you would fund next with `2x` the compute budget.
