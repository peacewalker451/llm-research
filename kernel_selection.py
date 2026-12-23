#!/usr/bin/env python3
"""CPU pilot for quasi-linear-kernel data selection.

The recommended master's topic is data efficiency rather than another generic
LoRA router.  This script tests whether a small, local-kernel selector can pick
instruction examples that preserve language x constraint coverage under a fixed
fine-tuning budget.  The downstream model here is a NumPy softmax proxy; the
thesis version replaces it with LoRA SFT and MaXIFE.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def one_hot(y, k):
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), y] = 1
    return out


def fit_softmax(X, y, epochs=400, lr=0.15, l2=1e-3):
    Xb = np.c_[X, np.ones(len(X))]
    W = np.zeros((Xb.shape[1], int(y.max()) + 1))
    Y = one_hot(y, W.shape[1])
    for _ in range(epochs):
        p = softmax(Xb @ W)
        W -= lr * (Xb.T @ (p - Y) / len(X) + l2 * np.r_[W[:-1], np.zeros((1, W.shape[1]))])
    return W


def predict(X, W):
    return softmax(np.c_[X, np.ones(len(X))] @ W)


def make_pool(seed, n_per_group=100):
    rng = np.random.default_rng(seed)
    languages, tasks, dim, classes = 6, 4, 18, 4
    lang = rng.normal(size=(languages, dim))
    task = rng.normal(size=(tasks, dim))
    family = np.arange(languages) // 2
    family_vec = rng.normal(size=(3, dim))
    rows, ys, groups = [], [], []
    for li in range(languages):
        for ti in range(tasks):
            for _ in range(n_per_group):
                x = lang[li] + task[ti] + family_vec[family[li]]
                x += 0.9 * lang[li] * task[ti] + rng.normal(scale=0.75, size=dim)
                # A nonlinear, language/task-dependent instruction category.
                score = x[0] * x[1] + 0.4 * x[2] - 0.3 * x[3]
                y = int((score > 0)) + 2 * int((x[4] + 0.5 * x[5]) > 0)
                rows.append(x)
                ys.append(y % classes)
                groups.append((li, ti))
    X, y, groups = np.asarray(rows), np.asarray(ys), np.asarray(groups)
    # Keep a held-out pool with the same group distribution for the downstream test.
    test = rng.random(len(X)) < 0.25
    mu, sd = X[~test].mean(0), X[~test].std(0) + 1e-8
    return (X[~test] - mu) / sd, y[~test], groups[~test], (X[test] - mu) / sd, y[test], groups[test]


def group_quota(groups, budget):
    keys = sorted({tuple(g) for g in groups.tolist()})
    q = max(1, budget // len(keys))
    quotas = {k: q for k in keys}
    while sum(quotas.values()) > budget:
        quotas[keys[-1]] -= 1
    return quotas


def random_balanced(X, y, groups, budget, rng):
    quotas = group_quota(groups, budget)
    chosen = []
    for g, q in quotas.items():
        ids = np.flatnonzero((groups == g).all(1))
        chosen.extend(rng.choice(ids, size=min(q, len(ids)), replace=False))
    rest = np.setdiff1d(np.arange(len(X)), np.asarray(chosen))
    if len(chosen) < budget:
        chosen.extend(rng.choice(rest, size=budget - len(chosen), replace=False))
    return np.asarray(chosen[:budget])


def farthest_balanced(X, groups, budget, rng):
    # Seed one point per group, then greedily maximize distance to selected points.
    quotas = group_quota(groups, budget)
    chosen = []
    for g in quotas:
        ids = np.flatnonzero((groups == g).all(1))
        chosen.append(int(rng.choice(ids)))
    min_dist = ((X - X[chosen[0]]) ** 2).sum(1)
    while len(chosen) < budget:
        candidate = int(np.argmax(min_dist))
        if candidate in chosen:
            min_dist[candidate] = -1
            continue
        chosen.append(candidate)
        min_dist = np.minimum(min_dist, ((X - X[candidate]) ** 2).sum(1))
    return np.asarray(chosen)


def quasi_linear_scores(X, y, seed):
    rng = np.random.default_rng(seed)
    global_p = predict(X, fit_softmax(X, y, epochs=250))
    anchor_ids = rng.choice(len(X), size=12, replace=False)
    anchors = X[anchor_ids]
    dist2 = ((X[:, None] - anchors[None]) ** 2).mean(2)
    phi = np.exp(-dist2 / (2 * 1.2**2))
    phi /= phi.sum(1, keepdims=True) + 1e-8
    local_X = np.c_[X, phi]
    local_p = predict(local_X, fit_softmax(local_X, y, epochs=250))
    disagreement = (global_p * (np.log(global_p + 1e-9) - np.log(local_p + 1e-9))).sum(1)
    entropy = -(global_p * np.log(global_p + 1e-9)).sum(1)
    nearest = dist2.min(1)
    novelty = (nearest - nearest.min()) / (np.ptp(nearest) + 1e-8)
    return disagreement + 0.35 * entropy + 0.25 * novelty


def quasi_linear_select(X, y, groups, budget, seed):
    scores = quasi_linear_scores(X, y, seed)
    quotas = group_quota(groups, budget)
    chosen = []
    for g, q in quotas.items():
        ids = np.flatnonzero((groups == g).all(1))
        ranked = ids[np.argsort(scores[ids])[::-1]]
        chosen.extend(ranked[: min(q, len(ranked))])
    chosen = list(map(int, chosen))
    remaining = np.setdiff1d(np.arange(len(X)), np.asarray(chosen))
    ranked = remaining[np.argsort(scores[remaining])[::-1]]
    chosen.extend(map(int, ranked[: budget - len(chosen)]))
    return np.asarray(chosen)


def evaluate(X, y, groups, Xt, yt, budget, seed):
    rng = np.random.default_rng(seed + 100)
    selectors = {
        "random_balanced": random_balanced(X, y, groups, budget, rng),
        "farthest_point": farthest_balanced(X, groups, budget, rng),
        "quasi_linear": quasi_linear_select(X, y, groups, budget, seed),
    }
    out = {}
    for name, ids in selectors.items():
        W = fit_softmax(X[ids], y[ids])
        p = predict(Xt, W)
        out[name] = {
            "accuracy": float((p.argmax(1) == yt).mean()),
            "nll": float(-np.log(np.clip(p[np.arange(len(yt)), yt], 1e-9, 1)).mean()),
            "selected": len(ids),
            "language_coverage": int(len(set(groups[ids, 0].tolist()))),
            "task_coverage": int(len(set(groups[ids, 1].tolist()))),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 7, 21])
    ap.add_argument("--budget-fraction", type=float, default=0.125)
    ap.add_argument("--output", default="llm_research/kernel_selection_results.json")
    args = ap.parse_args()
    all_results = []
    for seed in args.seeds:
        X, y, groups, Xt, yt, _ = make_pool(seed)
        budget = int(len(X) * args.budget_fraction)
        start = time.perf_counter()
        result = evaluate(X, y, groups, Xt, yt, budget, seed)
        result["seed"] = seed
        result["budget"] = budget
        result["seconds"] = time.perf_counter() - start
        all_results.append(result)
    Path(args.output).write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
