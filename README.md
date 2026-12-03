# Asym-Dock: RGB pose estimation, geometric pushing and a learned residual

A policy that docks an L-shaped block into an asymmetric dock from a single 128×128 RGB camera and 4-D proprioception. The submitted policy runs in three stages:

1. A **pose CNN** estimates where the dock and block are.
2. A **geometric pushing controller** turns those poses into a velocity command.
3. A **PPO residual** corrects that command.

The short write-up is [`REPORT.pdf`](REPORT.pdf), at two pages. This page gives the full details, and [`RUN.md`](RUN.md) has the exact commands to reproduce everything.

| | |
|---|---|
| Success on 800 fresh episodes (200 seeds × 4 conditions) | **71.0%** [67.8, 74.0] |
| Starter BC baseline (domain randomization, 20 seeds) | 0/20 [0, 16.1%] |
| Latency, GPU (V100): mean / p99 / first call | 2.5 / 2.8 / 2.5 ms (limit 10 / 25 / 50) |
| Latency, CPU (1 thread): mean / p99 | 15.8 / 18.1 ms (limit 30 / 50) |
| External compute cost | $0 (university cluster) |

All intervals are 95%. Rates use Wilson intervals. Differences between two policies are paired: both run the same episodes, and we bootstrap over those episodes.

---

## 1. Audit of the starter kit

### Environment (`asym_dock/env.py` → `fixed_env.py`)

`fixed_env.py` subclasses the starter environment and keeps its physics and success check. You can select it with `python eval.py --env fixed`.

| Issue | Evidence | Fix |
|---|---|---|
| The nominal reset sampler silently falls back to hard-coded placements | On demo seeds 0–119, the block used the fallback position on 120/120 seeds and the pin on 43/120. The fixed sampler needs it 0 times. | Dock, block and pin are sampled jointly, with a clearance check along the mouth axis. Randomized resets are unchanged: joint positions are identical on all 120 seeds. |
| The reward uses unwrapped yaw error | Two contact-free poses with a 2° error on either side of ±π differ by 0.93 in reward. The fixed reward makes the difference < 1e-6. | Wrapped yaw error. |
| A per-step contact bonus rewards pushing without docking | Scored on the same trajectories, a failure (seed 1018) got +33.16 and a success (seed 1019) +12.77. Under the fixed reward they get −30.89 and +7.17. | Bonus removed. |
| Timeouts are reported as termination | At step 200 the env returns `terminated=True, truncated=False`, so value bootstrapping treats a timeout as a true terminal state. | Timeouts now return `truncated`. A stable pose still succeeds after its settling steps. |

### Dataset (`data/demos.npz`)

- **Start states.** All 120 initial observations match *nominal* resets to within 1e-5, and none match a domain-randomized reset. The demos therefore cover none of the randomized conditions the policy is graded on.
- **Success labels.** We replayed the stored actions from the stored seeds:
  - 79 of the 109 "success" episodes reach `true_success` within their recorded actions;
  - 20 more succeed only after up to 10 extra zero-action steps;
  - the remaining 10 never succeed under replay: 6 reach the pose tolerance but do not settle, and 4 never reach it.
  - None of the 11 "failure" episodes succeeds.
- **Use in this project.** We did not train on the demos.

### Evaluation setup

- **Seed overlap.** The evaluator's default seeds 100–119 are demo layouts: 18 of the 20 are successful training trajectories. The default is now 1000–1019.
- **Too few episodes.** 20 episodes per mode give intervals about ±20 pp wide, which is too wide to rank methods.
- **Mixed shifts.** The local `nominal` and `domain_rand` modes do not separate the physics shift from the visual shift.

We therefore wrote `routes/shift_eval.py`, a **paired proxy of the four held-out splits**:

| Condition | What changes relative to the starter's domain randomization |
|---|---|
| base | nothing |
| physics | friction μ ∈ [0.12, 0.85], centre-of-mass offset ±5 cm, block mass ×[0.55, 1.65] |
| visual | camera position and target jitter, FOV ∈ [44°, 56°], light direction and colour, distractor colours, procedural table texture |
| combined | physics and visual together |

Shift parameters come from their own RNG per seed. Each seed therefore starts from the **same initial layout in all four conditions**, which the script checks by hashing the layout. That makes the four conditions directly comparable. The ranges are our own guess at the hidden splits.

**Seed discipline.** Each purpose has its own disjoint seed range:

| Seeds | Purpose |
|---|---|
| 1000+ | development |
| 36000+ | shift-development |
| 47000+ | local "final" checks used during development |
| 60000–60199 | simulated tuning |
| 68000–68499 | controller ablation |
| **52000–52199** | all real-render results in this README; never used to choose anything |

---

## 2. Method

### 2.1 Pose CNN (`submission/pose_net.py`, trained by `routes/pose/`)

- **Architecture.** A ResNet-style encoder with 8.3M parameters: four stride-2 stages (48→96→160→192 channels), each followed by a residual block with GroupNorm and ELU, then a 512-unit FC layer.
- **Input.** The RGB frame plus two CoordConv channels; the pin's xy position from proprio is fed in as well.
- **Output.** Dock pose, block pose, and block pose relative to the dock, each as (x, y, cos θ, sin θ).
- **Temporal handling.** The dock never moves, so its estimate is averaged over the first 5 frames of an episode and then frozen. The block is estimated every frame.
- **Data** (`routes/pose/data.py`). 380,754 labelled frames from 6,000 rendered episodes, rendered in 8.5 min with 30 workers.
  - Episodes are driven by the geometric controller on true poses, by random smooth actions, or start near the dock. This covers the states the deployed policy visits, including contact and insertion.
  - 80% of episodes use randomized appearance. Physics ranges are wide and there are 0–4 distractors.
- **Training.** 30 epochs, lr 5e-4, one V100, 1 h 55 min.

### 2.2 Geometric controller (`submission/dock_controller.py`)

A hand-designed quasi-static pushing controller for the L-block, built in three layers:

- **Base pusher.** It chooses a contact point and pushing direction on the block that moves the block toward the target. It uses a lever law to trade translation against rotation.
- **Collision-aware routing.** The pin travels around the block and dock instead of through them, using tangent paths. A stuck detector triggers recovery, and a deadlock rule breaks oscillations between contact points.
- **Insertion tracking.** The block is first pushed to a staging pose in front of the mouth (a waypoint 15.5 cm in front of the dock centre; insertion starts once the block is within 4.3 cm laterally and 30° in yaw). It is then inserted along the mouth line with pure-pursuit lookahead, with push speed scaled between 0.30 and 0.55.
- **Mouth push-point filter.** Push points that would drive the pin into the mouth walls are rejected.

### 2.3 PPO residual (`submission/pose_residual.py`, trained by `routes/ppo/train_ppo.py` and `routes/residual/env.py`)

- **Action.** A correction expressed in the dock frame and added to the controller command. It is clipped to ±0.6 action units, or to ±0.15 once the block is estimated to be docked so that it can settle.
- **Actor.** An MLP with 3×256 units (140k parameters). Its 27-D observation contains only quantities available at test time:
  - the estimated block pose in the dock frame, and its change since the last step;
  - the pin position and velocity, expressed in the dock frame and in the block frame;
  - the dock pose estimate;
  - the controller's current and previous command;
  - time, plus the controller's phase flags.
- **Asymmetric critic.** An MLP with 512-512-256 units. It also sees the true dock-frame state, friction, block mass, centre-of-mass offset and which distractors are heavy.
- **Training environment.** A state-based simulator that never renders, run on 38 workers.
  - Pose inputs are corrupted to imitate the CNN:
    - a fixed per-episode dock error (σ 5 mm and 2°, scaled by 0.4);
    - per-step block noise (σ 8 mm and 3°) plus a per-episode bias;
    - 3% outliers;
    - a per-episode noise scale ∈ [0.5, 1.5].
  - Physics uses the wide ranges.
- **Reward.** Potential-based progress on a mouth-aware block distance, plus small in-zone and settling bonuses and a residual-magnitude penalty. Success adds a bonus proportional to the time left.
- **Training run.** PPO with γ = 0.99, λ = 0.95, clip 0.2. The submitted actor is the 6M-step checkpoint, reached after 37 min on 40 cores.

### 2.4 What did not work

Pure RL (PPO and SAC) and behaviour cloning did not reach useful success rates within the budget. That is why we combined an engineered controller with a learned residual.

---

## 3. Results

### 3.1 Ablations

![Ablations](report/fig_ablation.png)

**(a) Controller on true poses.** 1,000 episodes per row: 500 with the starter's randomization and 500 with wide physics ranges. All rows use the same seeds (68000–68499).

| Controller | starter rand. (/500) | wide (/500) | Success [95% CI] | Δ vs. previous row |
|---|---:|---:|---:|---:|
| Base pushing controller | 96 | 94 | 19.0% [16.7, 21.5] | — |
| + collision-aware routing | 183 | 158 | 34.1% [31.2, 37.1] | +15.1 [+11.6, +18.5] |
| + insertion tracking | 331 | 314 | 64.5% [61.5, 67.4] | +30.4 [+26.7, +34.1] |
| + mouth push-point filter (final) | 333 | 320 | 65.3% [62.3, 68.2] | +0.8 [−0.2, +1.8] |

**(b) Full RGB policy.** 800 episodes per row: the same 200 seeds (52000–52199) under each of the 4 conditions.

| Configuration | base | visual | physics | combined | Success [95% CI] |
|---|---:|---:|---:|---:|---:|
| small pose CNN + controller | 136 | 127 | 119 | 120 | 62.7% [59.3, 66.0] |
| ResNet pose CNN + controller | 127 | 123 | 108 | 120 | 59.8% [56.3, 63.1] |
| small pose CNN + controller + residual | 139 | 138 | 144 | 131 | 69.0% [65.7, 72.1] |
| **ResNet pose CNN + controller + residual (submitted)** | **145** | **151** | **141** | **131** | **71.0% [67.8, 74.0]** |
| reference: true poses + controller | 135 | 135 | 131 | 131 | 66.5% [63.2, 69.7] |

Each condition has 200 episodes. Paired differences on the same 800 episodes:

| Comparison | Δ (pp) [95% CI] |
|---|---:|
| residual, with ResNet | **+11.2** [+7.5, +15.1] |
| residual, with small CNN | +6.2 [+2.6, +9.9] |
| true poses vs ResNet (no residual): cost of perception | +6.8 [+3.2, +10.2] |
| submitted vs true-pose controller | +4.5 [+0.6, +8.2] |
| ResNet vs small CNN, no residual | −3.0 [−6.6, +0.6] |
| ResNet vs small CNN, with residual | +2.0 [−1.2, +5.4] |

What the ablations show:

- **The residual helps with either CNN.** It also lifts the policy *above* the controller running on true poses, so it corrects the controller's own mistakes, not only perception error.
- **The two pose CNNs are statistically indistinguishable.** We submitted the ResNet because it scored higher with the residual, and its CUDA inference path meets the GPU latency budget comfortably. On CPU alone the small CNN is faster.
- **The mouth push-point filter makes no significant difference.** We kept it because it was ahead (about +2 pp) on an earlier confirmation set, and the submitted policy was evaluated with it.

### 3.2 Failure analysis by shift

![Failures](report/fig_failures.png)

The table gives the paired change in success rate versus *base*, in pp, on the same 200 seeds:

| | visual | physics | combined |
|---|---:|---:|---:|
| submitted policy | +3.0 [−3.0, +9.0] | −2.0 [−8.5, +5.0] | **−7.0 [−14.0, −0.5]** |
| without residual (ResNet + controller) | −2.0 [−9.0, +5.0] | **−9.5 [−17.0, −1.5]** | −3.5 [−11.5, +4.5] |
| true poses + controller | 0.0 | −2.0 [−9.0, +5.0] | −2.0 [−9.0, +5.5] |

- **Visual shift.** It has no measurable cost. The pose CNN was trained on heavily randomized appearance. With true poses the change is exactly 0, because the visual shift does not change the physics; this confirms the pairing.
- **Physics shift.** Without the residual the policy loses 9.5 pp. With the residual, which was trained with a critic that sees the hidden physics, the loss is not significant.
- **Combined shift.** This is the only significant drop for the submitted policy.

Outcome of each episode for the submitted policy:

| Condition | success | reached docked pose, not settled | touched block, never docked | never touched |
|---|---:|---:|---:|---:|
| base | 145 | 6 | 45 | 4 |
| visual | 151 | 0 | 46 | 3 |
| physics | 141 | 4 | 51 | 4 |
| combined | 131 | 1 | 65 | 3 |

- **Where failures end.** Failed episodes finish a median of 14.5–16.4 cm from the goal. The policy usually does not get the block to the mouth in time, rather than missing at the last centimetre.
- **Failure mechanisms.** Diagnostics with true poses (200 seeds) split the failures as follows:
  - About 16% of episodes are **moving but late**. Each switch between contact points costs about 30 steps, and the mouth leaves only ±1.5 cm of clearance.
  - About 8% are **blocked by distractors**, which the controller does not model. Removing distractors gives at most +5–6 pp.
  - About 3% end **wedged at the mouth**.

### 3.3 Other local checks (development suites, used during development)

| Suite | Episodes | Success |
|---|---:|---:|
| local final suite (seeds 47000+, 4 conditions × 50) | 200 | 153 (base 42, visual 42, physics 35, combined 34) |
| shift-development (36000+) | 80 | 54 |
| development (1000+) | 40 | 30 |

These seeds influenced development decisions, so they are optimistic. Use the fresh 52000+ results above as the reference.

### 3.4 Reproducibility

- **Release code matches the development code.** The release code under `submission/` and `routes/` is a trimmed copy of the development code. In a step-by-step check on CPU, both versions produce bit-identical actions on the same rendered episodes.
- **Pose-CNN training is not bit-deterministic.** Two GPU training runs with identical code differ by about 3e-6 in the weights after one epoch.
- **Batched evaluation varies at the episode level.** Single-process rollouts are deterministic. Repeating the parallel 160-episode evaluation (seeds 52000–52039 × 4 conditions) on GPU, however, flips up to 12% of individual episode outcomes; we did not isolate the cause. The total stays within 117–120 of 160. Compare policies by aggregate rates over several hundred paired episodes, not episode by episode.
- **Seeds and worker counts.** Data generation and PPO derive their seeds from the worker index, so keep the worker counts given in `RUN.md`.

---

## 4. Compute and cost

- **Hardware.** Aalto University's Triton cluster: Tesla V100 GPUs plus a few A100 and H200 jobs, and 32–40-core CPU nodes. External spending was **$0**.
- **Total usage** (Slurm accounting over the whole project, including dead ends):
  - 977 jobs, between 2 Dec 16:25 and 3 Dec 23:52;
  - **10.6 GPU-hours**: 10.1 V100, 0.15 A100, 0.15 H200;
  - **400 CPU-core-hours**.
- **Human time.** About 9 hours.
- **Retraining the submitted model:**

  | Step | Hardware | Wall-clock |
  |---|---|---:|
  | Pose-data rendering | 30 workers + V100 | 8.5 min |
  | Pose-CNN training | 1× V100 | 1 h 55 min |
  | PPO residual, to 6M steps | 40 CPU cores | 37 min |

## 5. Limitations and next steps

**Limitations**

- Every result comes from a single training seed per stage.
- The shift conditions are our approximation of the hidden splits. Our physics shift does not add extra distractors, unlike the official OOD-Physics description.

**With 2× budget we would fund:**

1. **3–5 training seeds per stage**, to report seed variance. This costs under 3 GPU-hours per seed.
2. **Distractor-aware perception and routing**, worth up to +5–6 pp.
3. **A final residual stage trained on rendered frames through the real pose CNN**, instead of on simulated noise, aimed at the combined-shift gap.
4. **A harder physics proxy** with more and heavier distractors.

## Repository layout

| Path | Content |
|---|---|
| `submission/` | deployed policy: `policy.py` (`load_policy`), `pose_residual.py`, `pose_net.py`, `dock_controller.py`, `residual_common.py`, `checkpoint/policy.pt` |
| `fixed_env.py`, `eval.py` | corrected environment, and the starter evaluator with fixed default seeds and an `--env fixed` option |
| `routes/pose/` | pose-data rendering and pose-CNN training |
| `routes/ppo/`, `routes/residual/` | PPO with asymmetric critic, residual training environment, simulated evaluation, checkpoint bundling |
| `routes/shift_eval.py` | paired base / physics / visual / combined evaluation |
| `report/` | figures, the numbers behind them (`*.json`), the figure script, and the PDF source |
| `asym_dock/` | unmodified starter environment |
| `REPORT.pdf`, `RUN.md` | two-page report; reproduction commands |
