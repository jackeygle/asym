"""PPO for the residual policy (routes/residual/env.py), with an asymmetric critic.

The actor sees only test-time quantities (simulated pose estimates, proprio, the controller's
command); the critic also gets privileged simulator state. Workers each hold several
render-free ResidualEnv instances and auto-reset them. Timeouts are treated as terminal;
the observation includes elapsed time. Checkpoints: <out>/actor_XXXM.pt every --save-every steps.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------- workers
def _worker(remote, seed: int, n_envs: int, near_prob: float, reward_version: int = 1, noslip=None,
            env_name: str = "teacher", controller: str = "v1", res_noise: float = 1.0) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    from routes.ppo.state_env import TeacherEnv, privileged_extra

    rng = np.random.default_rng(seed)
    from routes.residual.env import ResidualEnv

    envs = [ResidualEnv(wide_physics=True, near_start_prob=near_prob, noslip_iterations=noslip, controller=controller,
                        noise=res_noise)
            for _ in range(n_envs)]

    def priv_of(e):
        return e.priv() if hasattr(e, "priv") else privileged_extra(e)
    ret = np.zeros(n_envs)

    def new_seed() -> int:
        return int(rng.integers(10_000_000, 2_000_000_000))

    def reset_all():
        obs = [e.reset(seed=new_seed())[0] for e in envs]
        return np.stack(obs), np.stack([priv_of(e) for e in envs])

    while True:
        cmd, data = remote.recv()
        if cmd == "reset":
            remote.send(reset_all())
        elif cmd == "step":
            obs, rew, done, ends = [], [], [], []
            for i, (e, a) in enumerate(zip(envs, data)):
                o, r, term, trunc, info = e.step(a)
                ret[i] += r
                d = term or trunc
                if d:
                    ends.append((info["success"], info["near"], info["kp"], ret[i], e._step_count))
                    ret[i] = 0.0
                    o, _ = e.reset(seed=new_seed())
                obs.append(o)
                rew.append(r)
                done.append(d)
            priv = np.stack([priv_of(e) for e in envs])
            remote.send((np.stack(obs), priv, np.array(rew, np.float32), np.array(done), ends))
        elif cmd == "close":
            remote.close()
            return


class VecEnv:
    def __init__(self, n_workers: int, per_worker: int, seed: int, near_prob: float, reward_version: int = 1,
                 noslip=None, env_name: str = "teacher", controller: str = "v1", res_noise: float = 1.0) -> None:
        ctx = mp.get_context("spawn")
        self.remotes, self.procs = [], []
        for w in range(n_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, seed * 100_003 + w, per_worker, near_prob, reward_version, noslip, env_name, controller, res_noise), daemon=True)
            p.start()
            self.remotes.append(a)
            self.procs.append(p)
        self.per = per_worker

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        res = [r.recv() for r in self.remotes]
        return np.concatenate([x[0] for x in res]), np.concatenate([x[1] for x in res])

    def step(self, actions: np.ndarray):
        for i, r in enumerate(self.remotes):
            r.send(("step", actions[i * self.per : (i + 1) * self.per]))
        res = [r.recv() for r in self.remotes]
        ends = [e for x in res for e in x[4]]
        return (
            np.concatenate([x[0] for x in res]),
            np.concatenate([x[1] for x in res]),
            np.concatenate([x[2] for x in res]),
            np.concatenate([x[3] for x in res]),
            ends,
        )

    def close(self) -> None:
        for r in self.remotes:
            r.send(("close", None))
        for p in self.procs:
            p.join(timeout=5)


# ---------------------------------------------------------------- networks
def mlp(i: int, sizes: list[int], o: int) -> nn.Sequential:
    layers, d = [], i
    for h in sizes:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    """Gaussian policy. With state_std the network also outputs log-std, so it can
    learn to stop exploring where precision matters (the settle test needs |v| < 0.04 m/s)."""

    def __init__(self, obs_dim: int, hidden=(256, 256, 256), state_std: bool = False, init_log_std: float = -0.7) -> None:
        super().__init__()
        self.state_std = state_std
        self.mu = mlp(obs_dim, list(hidden), 4 if state_std else 2)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))
        nn.init.orthogonal_(self.mu[-1].weight, 0.01)
        nn.init.zeros_(self.mu[-1].bias)
        if state_std:
            with torch.no_grad():
                self.mu[-1].bias[2:] = init_log_std

    def dist(self, obs):
        out = self.mu(obs)
        if self.state_std:
            return torch.distributions.Normal(out[:, :2], out[:, 2:].clamp(-4.0, 0.5).exp())
        return torch.distributions.Normal(out, self.log_std.exp().expand(obs.shape[0], 2))

    @torch.no_grad()
    def act_det(self, obs: np.ndarray) -> np.ndarray:
        out = self.mu(torch.as_tensor(obs, dtype=torch.float32))[:, :2]
        return np.clip(out.numpy(), -1, 1)


def load_actor(path) -> "Actor":
    st = torch.load(path, map_location="cpu", weights_only=True)
    actor = Actor(st["obs_dim"], state_std=bool(st.get("state_std", False)))
    actor.load_state_dict(st["actor"])
    return actor


# ---------------------------------------------------------------- training
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=float, default=30e6)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--per-worker", type=int, default=8)
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--near-prob", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--target-kl", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--save-every", type=float, default=2e6)
    ap.add_argument("--reward-version", type=int, default=1)
    ap.add_argument("--state-std", action="store_true")
    ap.add_argument("--noslip", type=int, default=None, help="training-only solver override")
    ap.add_argument("--env", default="residual", choices=["residual"])
    ap.add_argument("--controller", default="v1", help="controller preset the residual is added to (submission/dock_controller.py)")
    ap.add_argument("--res-noise", type=float, default=1.0, help="scale of the simulated pose-estimate noise (routes/residual/env.py)")
    ap.add_argument("--init-log-std", type=float, default=-0.7)
    ap.add_argument("--update-threads", type=int, default=0, help="torch threads during the update (workers idle)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    venv = VecEnv(args.workers, args.per_worker, args.seed, args.near_prob, args.reward_version, args.noslip, args.env, args.controller, args.res_noise)
    obs, priv = venv.reset()
    N, D, P = obs.shape[0], obs.shape[1], priv.shape[1]
    T = args.horizon
    print(f"envs={N} obs_dim={D} priv_dim={P} batch={N * T}", flush=True)

    actor = Actor(D, state_std=args.state_std, init_log_std=args.init_log_std)
    critic = mlp(D + P, [512, 512, 256], 1)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=args.lr, eps=1e-5)

    buf_o = torch.zeros(T, N, D)
    buf_p = torch.zeros(T, N, P)
    buf_a = torch.zeros(T, N, 2)
    buf_lp = torch.zeros(T, N)
    buf_r = torch.zeros(T, N)
    buf_d = torch.zeros(T, N)
    buf_v = torch.zeros(T, N)

    log_f = open(args.out / "train_log.csv", "w", newline="")
    log = csv.writer(log_f)
    log.writerow(["update", "steps", "sps", "episodes", "succ_full", "n_full", "succ_near", "n_near",
                  "kp_full_cm", "ret_full", "len_full", "std", "kl", "vloss"])
    step, upd, t0, next_save = 0, 0, time.time(), args.save_every
    ends_acc: list = []
    o_t, p_t = torch.as_tensor(obs), torch.as_tensor(priv)

    while step < args.steps:
        for g in opt.param_groups:
            g["lr"] = args.lr * max(0.1, 1.0 - step / args.steps)
        for t in range(T):
            with torch.no_grad():
                dist = actor.dist(o_t)
                a = dist.sample()
                lp = dist.log_prob(a).sum(-1)
                v = critic(torch.cat([o_t, p_t], -1)).squeeze(-1)
            obs, priv, r, d, ends = venv.step(a.numpy())
            buf_o[t], buf_p[t], buf_a[t], buf_lp[t], buf_v[t] = o_t, p_t, a, lp, v
            buf_r[t] = torch.as_tensor(r)
            buf_d[t] = torch.as_tensor(d, dtype=torch.float32)
            ends_acc += ends
            o_t, p_t = torch.as_tensor(obs), torch.as_tensor(priv)
        step += N * T
        upd += 1

        with torch.no_grad():
            last_v = critic(torch.cat([o_t, p_t], -1)).squeeze(-1)
        adv = torch.zeros(T, N)
        gae = torch.zeros(N)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else buf_v[t + 1]
            nonterm = 1.0 - buf_d[t]
            delta = buf_r[t] + args.gamma * nv * nonterm - buf_v[t]
            gae = delta + args.gamma * args.lam * nonterm * gae
            adv[t] = gae
        ret = adv + buf_v

        torch.set_num_threads(args.update_threads or max(2, args.workers // 2))
        bo, bp, ba = buf_o.reshape(-1, D), buf_p.reshape(-1, P), buf_a.reshape(-1, 2)
        blp, badv, bret = buf_lp.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        B = bo.shape[0]
        mb = B // args.minibatches
        kls, vls = [], []
        stop = False
        for _ in range(args.epochs):
            perm = torch.randperm(B)
            for s in range(0, B, mb):
                idx = perm[s : s + mb]
                dist = actor.dist(bo[idx])
                nlp = dist.log_prob(ba[idx]).sum(-1)
                ratio = (nlp - blp[idx]).exp()
                pl = -torch.min(ratio * badv[idx], ratio.clamp(1 - args.clip, 1 + args.clip) * badv[idx]).mean()
                v = critic(torch.cat([bo[idx], bp[idx]], -1)).squeeze(-1)
                vl = 0.5 * ((v - bret[idx]) ** 2).mean()
                loss = pl + vl - args.ent * dist.entropy().sum(-1).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - (nlp - blp[idx])).mean().item()
                kls.append(kl)
                vls.append(vl.item())
                if kl > args.target_kl:
                    stop = True
                    break
            if stop:
                break
        torch.set_num_threads(2)

        if upd % 5 == 0 or step >= args.steps:
            full = [e for e in ends_acc if not e[1]]
            near = [e for e in ends_acc if e[1]]
            row = [
                upd, step, int(step / (time.time() - t0)), len(ends_acc),
                round(float(np.mean([e[0] for e in full])), 4) if full else "", len(full),
                round(float(np.mean([e[0] for e in near])), 4) if near else "", len(near),
                round(100 * float(np.mean([e[2] for e in full])), 2) if full else "",
                round(float(np.mean([e[3] for e in full])), 2) if full else "",
                round(float(np.mean([e[4] for e in full])), 1) if full else "",
                [round(x, 3) for x in actor.dist(buf_o[-1]).stddev.mean(0).tolist()],
                round(float(np.mean(kls)), 4), round(float(np.mean(vls)), 3),
            ]
            log.writerow(row)
            log_f.flush()
            print(row, flush=True)
            ends_acc = []
        if step >= next_save or step >= args.steps:
            torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "obs_dim": D,
                        "state_std": args.state_std, "steps": step}, args.out / f"actor_{step // 1_000_000:03d}M.pt")
            torch.save({"actor": actor.state_dict(), "obs_dim": D, "state_std": args.state_std, "steps": step}, args.out / "actor_last.pt")
            next_save += args.save_every
    venv.close()


if __name__ == "__main__":
    main()
