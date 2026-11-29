"""PPO (Schulman et al. 2017) minimal en PyTorch, avec masquage d'actions.
Réseau : 2 couches de 64 neurones (acteur et critique séparés)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np


def _torch():
    try:
        import torch
        return torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Le contrôleur RL nécessite PyTorch : pip install -r requirements-rl.txt") from exc


def build_net(obs_dim: int, n_actions: int):
    torch = _torch()
    nn = torch.nn

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.pi = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                                    nn.Linear(64, n_actions))
            self.v = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

        def dist(self, obs, mask):
            logits = self.pi(obs).masked_fill(~mask, -1e9)
            return torch.distributions.Categorical(logits=logits)

    return ActorCritic()


class Policy:
    def __init__(self, net):
        self.net = net

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        torch = _torch()
        with torch.no_grad():
            d = self.net.dist(torch.as_tensor(obs[None], dtype=torch.float32), torch.as_tensor(mask[None]))
            return int(torch.argmax(d.probs, dim=1).item())


def load_policy(path: str | Path) -> Policy:
    torch = _torch()
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    net = build_net(ckpt["obs_dim"], ckpt["n_actions"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return Policy(net)


def train_ppo(env, total_steps: int = 200_000, rollout: int = 2048, epochs: int = 10, minibatch: int = 256,
              gamma: float = 0.99, lam: float = 0.95, clip: float = 0.2, lr: float = 3e-4, ent_coef: float = 0.01,
              seed: int = 0, out_path: str | Path = "models/rl_policy.pt", log=print) -> Path:
    torch = _torch()
    torch.manual_seed(seed)
    net = build_net(env.observation_dim, env.n_actions)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    obs, info = env.reset(seed=seed)
    mask = info["action_mask"]
    t0, step, ep_ret, ep_viol, returns, viols = time.time(), 0, 0.0, 0, [], []
    while step < total_steps:
        B = {k: [] for k in ("obs", "mask", "act", "logp", "rew", "done", "val")}
        for _ in range(rollout):
            o = torch.as_tensor(obs[None], dtype=torch.float32)
            m = torch.as_tensor(mask[None])
            with torch.no_grad():
                d = net.dist(o, m)
                a = d.sample()
                v = net.v(o).squeeze()
            nobs, r, term, trunc, info = env.step(int(a.item()))
            for k, val in (("obs", obs), ("mask", mask), ("act", int(a.item())), ("logp", float(d.log_prob(a))),
                           ("rew", r), ("done", term or trunc), ("val", float(v))):
                B[k].append(val)
            ep_ret += r
            ep_viol += int(info["violation"])
            obs, mask = nobs, info["action_mask"]
            step += 1
            if term or trunc:
                returns.append(ep_ret)
                viols.append(ep_viol)
                ep_ret, ep_viol = 0.0, 0
                obs, info = env.reset()
                mask = info["action_mask"]
        with torch.no_grad():
            last_v = float(net.v(torch.as_tensor(obs[None], dtype=torch.float32)).squeeze())
        rew, done, val = map(np.array, (B["rew"], B["done"], B["val"]))
        adv = np.zeros(len(rew))
        gae = 0.0
        for t in range(len(rew) - 1, -1, -1):
            nv = last_v if t == len(rew) - 1 else val[t + 1]
            nonterm = 1.0 - float(done[t])
            delta = rew[t] + gamma * nv * nonterm - val[t]
            gae = delta + gamma * lam * nonterm * gae
            adv[t] = gae
        ret = adv + val
        O = torch.as_tensor(np.array(B["obs"]), dtype=torch.float32)
        M = torch.as_tensor(np.array(B["mask"]))
        A = torch.as_tensor(B["act"])
        LP = torch.as_tensor(B["logp"], dtype=torch.float32)
        ADV = torch.as_tensor((adv - adv.mean()) / (adv.std() + 1e-8), dtype=torch.float32)
        RET = torch.as_tensor(ret, dtype=torch.float32)
        n = len(A)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, minibatch):
                idx = perm[i:i + minibatch]
                d = net.dist(O[idx], M[idx])
                ratio = torch.exp(d.log_prob(A[idx]) - LP[idx])
                pg = -torch.min(ratio * ADV[idx], torch.clamp(ratio, 1 - clip, 1 + clip) * ADV[idx]).mean()
                vl = ((net.v(O[idx]).squeeze(-1) - RET[idx]) ** 2).mean()
                loss = pg + 0.5 * vl - ent_coef * d.entropy().mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if returns:
            log(f"  pas {step:>7}/{total_steps}  retour moyen {np.mean(returns[-20:]):8.2f}  "
                f"violations/épisode {np.mean(viols[-20:]):5.1f}  ({time.time() - t0:.0f} s)")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "obs_dim": env.observation_dim, "n_actions": env.n_actions}, out)
    return out
