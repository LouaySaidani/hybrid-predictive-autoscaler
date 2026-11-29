"""LSTM quantile (optionnel, nécessite PyTorch : pip install -r requirements-rl.txt).

Entrée : les L derniers z relatifs au niveau courant + phase (sin, cos).
Sortie : H x Q quantiles relatifs, perte pinball moyenne.
"""
from __future__ import annotations

import numpy as np

from agent.forecast.base import Forecaster
from agent.forecast.features import build_features


class QuantileLSTM(Forecaster):
    name = "lstm"

    def __init__(self, hidden: int = 32, epochs: int = 40, lr: float = 3e-3, random_state: int = 0, **kw):
        super().__init__(**kw)
        try:
            import torch  # noqa: F401
        except ImportError as exc:  # pragma: no cover - dépend de l'installation
            raise ImportError("QuantileLSTM nécessite PyTorch (pip install -r requirements-rl.txt)") from exc
        self.hidden, self.epochs, self.lr, self.seed = hidden, epochs, lr, random_state
        self.net = None

    def _tensors(self, z, origins, abs_steps):
        import torch

        X, lvl = build_features(z, origins, abs_steps, self.lags, self.season_steps)
        seq = X[:, : self.lags][:, ::-1].copy()                      # du plus ancien au plus récent
        extra = X[:, self.lags:]
        return torch.tensor(seq, dtype=torch.float32).unsqueeze(-1), torch.tensor(extra, dtype=torch.float32), lvl

    def _build(self, n_extra):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        H, Q, hid = self.horizon, len(self.quantiles), self.hidden

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(1, hid, batch_first=True)
                self.head = nn.Sequential(nn.Linear(hid + n_extra, 64), nn.ReLU(), nn.Linear(64, H * Q))

            def forward(self, seq, extra):
                _, (h, _) = self.lstm(seq)
                return self.head(torch.cat([h[-1], extra], dim=1)).view(-1, H, Q)

        return Net()

    def _train(self, z, origins):
        import torch

        seq, extra, lvl = self._tensors(z, origins, origins)
        ks = np.arange(1, self.horizon + 1)
        Y = torch.tensor(z[origins[:, None] + ks[None, :]] - lvl[:, None], dtype=torch.float32)
        self.net = self._build(extra.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        qs = torch.tensor(self.quantiles, dtype=torch.float32).view(1, 1, -1)
        n = len(Y)
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, 256):
                idx = perm[i:i + 256]
                pred = self.net(seq[idx], extra[idx])
                diff = Y[idx].unsqueeze(-1) - pred
                loss = torch.maximum(qs * diff, (qs - 1) * diff).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()

    def _predict_z(self, z, origins, abs_steps):
        import torch

        seq, extra, lvl = self._tensors(z, origins, abs_steps)
        with torch.no_grad():
            out = self.net(seq, extra).numpy()
        return out + lvl[:, None, None]
