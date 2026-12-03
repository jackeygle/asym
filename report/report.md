# Asym-Dock: pose CNN + geometric controller + PPO residual

**Summary.** On 800 fresh episodes the submitted policy succeeds **71.0% [67.8, 74.0]** of the time: 200 seeds, each run under four local conditions (base, physics, visual, combined). No tuning was done on these seeds. The starter BC policy scores 0/20 [0, 16.1%] under domain randomization. The provided verification script measures 2.5 ms per step on a V100 and 15.8 ms on one CPU thread (p99 2.8 / 18.1 ms). All intervals are 95%: Wilson for rates, paired bootstrap over the same episodes for differences.

## 1. Audit

**Environment** (`fixed_env.py`, selected with `eval.py --env fixed`).
- *Reset fallback.* The nominal sampler fell back to hard-coded placements for the block on 120/120 demo seeds and for the pin on 43/120. Dock, block and pin are now sampled jointly with a clearance check.
- *Unwrapped yaw.* The reward used unwrapped yaw, so equivalent 2° errors on either side of ±π differed by 0.93 reward.
- *Contact bonus.* A per-step contact bonus paid for pushing rather than docking: on the same trajectories a failure scored +33.2 and a success +12.8, versus −30.9 and +7.2 under the fixed reward.
- *Timeouts.* Timeouts were returned as `terminated`, so RL bootstrapping treated them as true terminals. They are now `truncated`.

**Dataset.** All 120 demos start from nominal resets, so they cover none of the graded randomized conditions. Of the 109 labelled successes, 79 replay to success, 20 more succeed only after extra idle steps, and 10 never do. We did not train on the demos.

**Evaluation.** The default seeds 100–119 are demo layouts, so we moved the default to 1000+. With 20 seeds the intervals are ±20 pp, and the local modes mix physics and visual shift.

We therefore wrote `routes/shift_eval.py`, a paired proxy of the held-out splits with the same layout per seed in every condition. *Physics* widens the friction, mass and centre-of-mass ranges. *Visual* jitters camera pose and field of view, lighting and distractor colours, and adds a procedural table texture. These ranges are our guess. Tuning, confirmation and final seeds are disjoint.

## 2. Method

**Pose CNN** (8.3M parameters). Input is RGB plus CoordConv channels and the pin position. Output is the dock and block poses; the dock pose is averaged over the first 5 frames and then frozen. It is trained on 381k frames from 6,000 rendered episodes, driven by the controller or by random actions. 80% of the episodes have randomized appearance, and each has 0–4 distractors.

**Geometric controller.** It picks a contact point on the L-block, routes around the dock, and pushes the block to a staging pose at the mouth. It then inserts the block along a line with lookahead.

**PPO residual** (140k parameters). It adds a dock-frame correction of at most ±0.6, reduced to ±0.15 once the block is estimated docked. The actor sees only test-time inputs. The asymmetric critic also sees true poses, friction, mass, centre of mass and distractor masses. It is trained in a state simulator with pose noise matched to the CNN's errors.

**Dead ends.** Pure RL (PPO, SAC) and behaviour cloning did not reach useful success rates, which is why we built this hybrid.

## 3. Ablations

<img src="fig_ablation.png" class="fig">

**(a) Controller with true poses** (n = 1000 per row, same seeds). Paired gains for each step: collision-aware routing +15.1 pp [+11.6, +18.5], insertion tracking +30.4 pp [+26.7, +34.1], and mouth push-point filter +0.8 pp [−0.2, +1.8], which is within noise.

**(b) Full RGB policy** (n = 800 per row, same episodes).
- The residual adds **+11.2 pp [+7.5, +15.1]** on top of the ResNet and +6.2 pp [+2.6, +9.9] on top of the small CNN.
- The final policy beats the true-pose controller by +4.5 pp [+0.6, +8.2], so the residual improves the controller itself, not only perception.
- The two CNNs are statistically indistinguishable (+2.0 pp [−1.2, +5.4]). We kept the ResNet because it scored higher and meets the GPU latency limit.

## 4. Failure analysis by shift

<img src="fig_failures.png" class="fig small">

Paired change in success rate versus *base*, in percentage points, on the same 200 seeds:

| | visual | physics | combined |
|---|---:|---:|---:|
| final policy | +3.0 [−3.0, +9.0] | −2.0 [−8.5, +5.0] | **−7.0 [−14.0, −0.5]** |
| without residual | −2.0 [−9.0, +5.0] | **−9.5 [−17.0, −1.5]** | −3.5 [−11.5, +4.5] |
| true poses + controller | 0.0 | −2.0 [−9.0, +5.0] | −2.0 [−9.0, +5.5] |

**By shift.**
- *Visual* has no measurable cost, because the pose CNN was trained on heavily randomized appearance. The exact 0 with true poses confirms the pairing.
- *Physics* costs 9.5 pp without the residual and is not significant with it.
- *Combined* is the only significant drop for the final policy.

**By failure mode.**
- Most failures (22.5–32.5% of episodes) touch the block but never reach the docked pose. They end a median 14.5–16.4 cm away, so they are not near-misses.
- With true poses, about 16% of episodes time out: each change of pushing side costs about 30 steps, and the mouth clearance is ±1.5 cm.
- About 8% are blocked by distractors, which the controller ignores.

## 5. Compute, cost and next steps

**Compute.** All work ran on Aalto's Triton cluster (V100 GPUs, 32–40-core CPU nodes), so external cost was **$0**. The whole project, dead ends included, used 977 Slurm jobs, 10.6 GPU-hours (10.1 of them on V100) and 400 CPU-core-hours. Human time was **about 9 hours**. Retraining the final model takes 8.5 min of rendering, 1 h 55 min of pose-CNN training on one V100, and 37 min of PPO on 40 cores.

**Limitations.**
- Each stage was trained with one seed.
- The shifts are our approximation; our physics shift adds no distractors.
- Parallel evaluation is not bit-reproducible. Rerunning 160 episodes flips up to 12% of individual outcomes, but the total stays at 117–120.

**With 2× budget:**
1. 3–5 training seeds per stage.
2. Distractor-aware perception and routing, worth up to +5–6 pp.
3. A last residual stage trained on rendered frames through the real pose CNN, aimed at the combined-shift gap.
4. A harder physics proxy with more and heavier distractors.
