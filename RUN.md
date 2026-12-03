# Reproducing the submitted policy

All commands run from the repository root. Install with `uv sync`. Rendering on a headless machine
needs `MUJOCO_GL=egl`. Times are for the hardware we used: Tesla V100 GPUs and 32–40 core CPU nodes.

## Use the submitted policy

```bash
uv run python -c "from submission.policy import load_policy; p = load_policy('submission/checkpoint'); print(type(p).__name__)"
MUJOCO_GL=egl uv run python eval.py --checkpoint submission/checkpoint --mode domain_rand --seeds 1000:1100
MUJOCO_GL=egl uv run python eval.py --checkpoint submission/checkpoint --mode domain_rand --seeds 1000:1100 --env fixed
```

At test time, `submission/` imports only NumPy and PyTorch. The pose CNN runs on CUDA when it is available and on CPU otherwise.

## Train from scratch

**1. Render pose-estimation data.** This takes 8.5 minutes with 30 workers.

```bash
MUJOCO_GL=egl uv run python -m routes.pose.data --out runs/pose/frames.npz \
    --episodes 6000 --v2-prob 0.5 --seed 11 --workers 30
```

The output is 380,754 labelled frames from 6,000 episodes.
- The episodes are driven by the geometric controller (presets v1 and v2) on true poses, by random smooth actions, or start near the dock.
- 80% of the episodes use randomized appearance.
- The physics ranges are wide, with 0–4 distractors.

**2. Train the pose CNN.** This takes 1 h 55 min on one V100.

```bash
uv run python -m routes.pose.train --data runs/pose/frames.npz --out runs/pose/res --arch res --epochs 30 --lr 5e-4
```

**3. Train the residual policy with PPO.** This is CPU-only and takes 37 minutes on 40 cores to reach 6M steps.

```bash
uv run python -m routes.ppo.train_ppo --env residual --out runs/residual --controller v6 --res-noise 0.4 \
    --noslip 0 --steps 40e6 --state-std --init-log-std -1.2 --near-prob 0.2 --workers 38 --update-threads 8
```

- The submitted actor is `runs/residual/actor_006M.pt`, and you can stop training once it has been written.
- Keep `--steps 40e6` all the same, because the learning-rate schedule depends on it.
- The residual is trained with controller preset v6 and deployed on v7. v7 is v6 plus the mouth push-point filter.

**4. Compare checkpoints in simulation (optional).** This uses paired seeds and simulated pose noise.

```bash
uv run python -m routes.residual.eval --controller v7 --noise 0.3 --ckpt zero runs/residual/actor_006M.pt \
    --seeds 70000:70400 --out runs/residual/eval.csv
```

**5. Build the submission checkpoint.**

```bash
uv run python -m routes.residual.bundle --pose runs/pose/res/policy.pt --actor runs/residual/actor_006M.pt \
    --out submission/checkpoint/policy.pt
```

**6. Evaluate on the local shift conditions.** The report numbers come from this step. With 16 workers and one V100 it takes about 4 minutes for the 800 episodes.

```bash
MUJOCO_GL=egl uv run python -m routes.shift_eval --checkpoint submission/checkpoint --seeds 52000:52200 --out shift.csv
uv run python report/make_figures.py   # redraws the report figures from report/*.json
uv run --with markdown --with weasyprint python report/build_pdf.py   # rebuilds REPORT.pdf
```

Random seeds are derived from the worker index. To regenerate the same data and rollouts, keep
`--workers 30` in step 1 and `--workers 38` in step 3.

GPU training is not bit-deterministic. Two pose-CNN runs with identical code differ by about 3e-6 in the weights after one epoch.

## Files

| Path | Content |
|---|---|
| `submission/` | deployed policy: `policy.py` (loader), `pose_residual.py`, `pose_net.py`, `dock_controller.py`, `residual_common.py`, `checkpoint/` |
| `routes/pose/` | data rendering and pose-CNN training |
| `routes/residual/` | residual environment, simulated evaluation, checkpoint bundling |
| `routes/shift_eval.py` | paired base / physics / visual / combined evaluation used in the report |
| `report/` | report figures, the numbers behind them (`*.json`), `make_figures.py`, and the PDF source (`report.md`, `build_pdf.py`) |
| `routes/ppo/` | PPO trainer with asymmetric critic, and the state/rendering environments it builds on |
| `fixed_env.py`, `eval.py` | corrected environment and evaluator (see README.md, Audit) |
| `asym_dock/` | unmodified starter environment |
