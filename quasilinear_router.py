#!/usr/bin/env python3
"""CPU-only prototype for a quasi-linear kernel adapter router.

The code intentionally avoids a deep-learning dependency so that the hypothesis
can be checked on a laptop before renting a GPU.  The synthetic data has a
language x task interaction; the test split contains interaction combinations
that are absent from training.  The quasi-linear router augments a global
linear map with locally weighted linear maps around learned/fixed anchors.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.zeros((len(y), n_classes), dtype=np.float64)
    out[np.arange(len(y)), y] = 1.0
    return out


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf <= hi if hi == 1 else conf < hi)
        if mask.any():
            value += mask.mean() * abs((pred[mask] == y[mask]).mean() - conf[mask].mean())
    return float(value)


def make_data(seed: int, n_per_combo: int = 160):
    rng = np.random.default_rng(seed)
    # Four languages grouped into two families and three instruction types.
    languages = 4
    tasks = 3
    dim = 12
    experts = 4
    lang = rng.normal(size=(languages, dim))
    task = rng.normal(size=(tasks, dim))
    family = np.array([0, 0, 1, 1])
    family_vec = rng.normal(size=(2, dim))
    rows, labels, meta = [], [], []
    for li in range(languages):
        for ti in range(tasks):
            for _ in range(n_per_combo):
                # Nonlinear interaction is deliberately small but systematic.
                x = lang[li] + task[ti] + family_vec[family[li]]
                x = x + 0.75 * (lang[li] * task[ti])
                x = x + rng.normal(scale=0.55, size=dim)
                # Expert 0 = general, 1/2 = task specialists, 3 = low-resource
                # language family specialist.  The rule is hidden from the model.
                label = (ti + (family[li] == 1)) % experts
                rows.append(x)
                labels.append(label)
                meta.append((li, ti))
    X = np.asarray(rows, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    meta = np.asarray(meta, dtype=np.int64)
    # Hold out two language-task combinations to test compositional transfer.
    test_mask = ((meta[:, 0] == 2) & (meta[:, 1] == 1)) | ((meta[:, 0] == 3) & (meta[:, 1] == 2))
    train_mask = ~test_mask
    # Standardize from training only, as in a real frozen-representation setup.
    mu, sd = X[train_mask].mean(0), X[train_mask].std(0) + 1e-8
    X = (X - mu) / sd
    return X[train_mask], y[train_mask], meta[train_mask], X[test_mask], y[test_mask], meta[test_mask]


@dataclass
class LinearRouter:
    W: np.ndarray

    @classmethod
    def init(cls, d: int, k: int, rng: np.random.Generator):
        return cls(rng.normal(scale=0.02, size=(d, k)))

    def logits(self, X: np.ndarray) -> np.ndarray:
        return X @ self.W

    def step(self, X: np.ndarray, y: np.ndarray, lr: float, l2: float):
        p = softmax(self.logits(X))
        grad = X.T @ (p - one_hot(y, p.shape[1])) / len(X) + l2 * self.W
        self.W -= lr * grad


@dataclass
class QuasiLinearRouter:
    W_global: np.ndarray
    W_local: np.ndarray
    anchors: np.ndarray
    bandwidth: float

    @classmethod
    def init(cls, X: np.ndarray, k: int, rng: np.random.Generator, anchors: int = 6):
        # Farthest-point-like random anchors provide local partitions cheaply.
        ids = rng.choice(len(X), size=anchors, replace=False)
        d = X.shape[1]
        return cls(
            rng.normal(scale=0.02, size=(d, k)),
            rng.normal(scale=0.02, size=(anchors, d, k)),
            X[ids].copy(),
            bandwidth=2.5,
        )

    def basis(self, X: np.ndarray) -> np.ndarray:
        dist2 = ((X[:, None, :] - self.anchors[None, :, :]) ** 2).mean(2)
        phi = np.exp(-dist2 / (2.0 * self.bandwidth**2))
        return phi / (phi.sum(1, keepdims=True) + 1e-8)

    def logits(self, X: np.ndarray) -> np.ndarray:
        phi = self.basis(X)
        local = np.einsum("na,adk,nd->nk", phi, self.W_local, X)
        return X @ self.W_global + local

    def step(self, X: np.ndarray, y: np.ndarray, lr: float, l2: float, balance: float):
        phi = self.basis(X)
        p = softmax(self.logits(X))
        target = one_hot(y, p.shape[1])
        err = p - target
        grad_g = X.T @ err / len(X) + l2 * self.W_global
        grad_l = np.einsum("na,nk,nd->adk", phi, err, X) / len(X) + l2 * self.W_local
        # Mild load balancing avoids a degenerate single-expert router.
        load = p.mean(0)
        grad_l += balance * np.einsum("a,dk->adk", phi.mean(0), np.tile(load - 1 / p.shape[1], (X.shape[1], 1)))
        self.W_global -= lr * grad_g
        self.W_local -= lr * grad_l


def metrics(model, X: np.ndarray, y: np.ndarray):
    p = softmax(model.logits(X))
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)).mean()
    return {
        "accuracy": float((p.argmax(1) == y).mean()),
        "nll": float(nll),
        "ece": ece(y, p),
        "mean_max_probability": float(p.max(1).mean()),
    }


def train(model, X, y, epochs, lr, l2, balance=0.0):
    for _ in range(epochs):
        if isinstance(model, QuasiLinearRouter):
            model.step(X, y, lr, l2, balance)
        else:
            model.step(X, y, lr, l2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=800)
    ap.add_argument("--output", default="llm_research/results.json")
    args = ap.parse_args()
    Xtr, ytr, _, Xte, yte, meta = make_data(args.seed)
    rng = np.random.default_rng(args.seed + 1)
    results = {"seed": args.seed, "epochs": args.epochs, "train_size": len(Xtr), "test_size": len(Xte)}
    for name in ("linear", "quasi_linear"):
        model = LinearRouter.init(Xtr.shape[1], 4, rng) if name == "linear" else QuasiLinearRouter.init(Xtr, 4, rng)
        start = time.perf_counter()
        train(model, Xtr, ytr, args.epochs, lr=0.08, l2=1e-3, balance=0.01)
        elapsed = time.perf_counter() - start
        results[name] = {"in_distribution": metrics(model, Xtr, ytr), "held_out_compositions": metrics(model, Xte, yte), "seconds": elapsed}
        if name == "quasi_linear":
            # Keep the artifact compact while documenting exactly which
            # compositions were held out from training.
            results[name]["held_out_combinations"] = sorted({tuple(row) for row in meta.tolist()})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
