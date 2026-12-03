"""Training: the autoencoder learns to reproduce its input (Keras ``fit(x_train, x_train)``)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import torch
from torch import nn

from ae12.utils import set_seed


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    loss: str = "bce"  # binary cross-entropy, the usual choice for [0, 1] pixels with a sigmoid output
    seed: int = 42


@dataclass
class History:
    loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    epoch_time: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor, batch_size: int = 1000) -> torch.Tensor:
    model.eval()
    return torch.cat([model(X[i : i + batch_size]) for i in range(0, len(X), batch_size)])


def train_autoencoder(model: nn.Module, X_train: torch.Tensor, X_val: torch.Tensor, cfg: TrainConfig,
                      verbose: bool = True) -> History:
    set_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    loss_fn = nn.BCELoss() if cfg.loss == "bce" else nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    hist = History()
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        perm = torch.randperm(len(X_train), generator=g)  # shuffle=True
        tot = 0.0
        for i in range(0, len(X_train), cfg.batch_size):
            x = X_train[perm[i : i + cfg.batch_size]]
            loss = loss_fn(model(x), x)  # input = target
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(x)
        val = loss_fn(predict(model, X_val), X_val).item()
        hist.loss.append(tot / len(X_train)); hist.val_loss.append(val)
        hist.epoch_time.append(time.perf_counter() - t0)
        if verbose:
            print(f"Epoch {epoch}/{cfg.epochs} - {hist.epoch_time[-1]:.0f}s - loss: {hist.loss[-1]:.4f} - val_loss: {val:.4f}",
                  flush=True)
    return hist


def train_classifier(model: nn.Module, X, y, X_val, y_val, epochs: int = 3, seed: int = 0) -> float:
    set_seed(seed)
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 128):
            idx = perm[i : i + 128]
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    return accuracy(model, X_val, y_val)


@torch.no_grad()
def accuracy(model: nn.Module, X, y) -> float:
    return (predict(model, X).argmax(1) == y).float().mean().item()
