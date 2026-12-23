"""Strict token-budgeted coreset selectors for MaXIFE + LoRA CCF-A comparison.

Implements all 7 selection methods under STRICT MATCHED TOKEN BUDGET:
  1. full              : all valid candidate samples
  2. random            : uniform random under exact token budget
  3. random_quota      : language x constraint hierarchical stratified random
  4. length_top        : longest responses/instructions under exact token budget
  5. kcenter           : farthest-point greedy coreset in embedding space (group-seeded)
  6. lang_separability : LangGPS-inspired language-separability margin + language quotas
  7. ql_select         : Quasi-Linear Kernel Coreset Selection (global linear ridge +
                         RBF-interpolated local quasi-linear ridge + dynamic greedy
                         coverage + hierarchical language x constraint floor quotas,
                         with clean CCF-A ablations: none, no_local, no_uncertainty,
                         no_coverage, no_quota)

Dual-backend design:
  - Uses fast vectorized NumPy when installed (Google Colab Pro+).
  - Falls back transparently to a clean pure-Python stdlib linear algebra engine
    (Gaussian elimination with partial pivoting + stdlib vector ops) when NumPy
    is absent, enabling 100% local unit-test verification on minimal Python 3.10.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from maxife_lab.config import ensure_dir, read_jsonl

try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover - verified in stdlib-only local environment
    np = None  # type: ignore
    _HAS_NUMPY = False

ALL_SELECTOR_METHODS: Tuple[str, ...] = (
    "full",
    "random",
    "random_quota",
    "length_top",
    "kcenter",
    "lang_separability",
    "ql_select",
)

QL_ABLATION_MODES: Tuple[str, ...] = (
    "none",
    "no_local",
    "no_uncertainty",
    "no_coverage",
    "no_quota",
)


@dataclass
class PoolFeatures:
    """Feature container aligned 1-to-1 with candidate_pool.jsonl records."""

    embeddings: Any  # np.ndarray [N, D] or list[list[float]]
    token_lengths: List[int]
    response_nll: Optional[List[Optional[float]]] = None
    response_entropy: Optional[List[Optional[float]]] = None
    valid_mask: Optional[List[bool]] = None


# ---------------------------------------------------------------------------
# Dual-Backend Math / Linear Algebra Helpers (NumPy + Pure-Python Stdlib)
# ---------------------------------------------------------------------------

def _is_finite(val: Any) -> bool:
    if val is None:
        return False
    try:
        f = float(val)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f)


def _minmax_norm(values: Sequence[float]) -> List[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    span = hi - lo
    if span <= 1e-12:
        return [0.0 for _ in values]
    return [(v - lo) / span for v in values]


def _zscore_list(values: Sequence[float]) -> List[float]:
    n = len(values)
    if n == 0:
        return []
    mu = sum(values) / n
    var = sum((v - mu) ** 2 for v in values) / n
    sd = math.sqrt(var)
    if sd <= 1e-12:
        return [0.0 for _ in values]
    return [(v - mu) / sd for v in values]


def _solve_linear_system_py(a: List[List[float]], b: List[float]) -> List[float]:
    """Solve A x = b via Gaussian elimination with partial pivoting (pure Python)."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]

    for col in range(n):
        # Partial pivot
        pivot_row = col
        max_abs = abs(mat[col][col])
        for r in range(col + 1, n):
            val = abs(mat[r][col])
            if val > max_abs:
                max_abs = val
                pivot_row = r
        if max_abs <= 1e-14:
            # Tiny diagonal nudge for numerical robustness
            mat[col][col] += 1e-8
            pivot_row = col
        if pivot_row != col:
            mat[col], mat[pivot_row] = mat[pivot_row], mat[col]

        piv = mat[col][col]
        row_c = mat[col]
        for r in range(col + 1, n):
            factor = mat[r][col] / piv
            if factor == 0.0:
                continue
            row_r = mat[r]
            row_r[col] = 0.0
            for c in range(col + 1, n + 1):
                row_r[c] -= factor * row_c[c]

    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = mat[r][n]
        row_r = mat[r]
        for c in range(r + 1, n):
            s -= row_r[c] * x[c]
        diag = row_r[r]
        x[r] = s / diag if abs(diag) > 1e-14 else 0.0
    return x


def _as_py_matrix(embeddings: Any, valid_indices: Sequence[int]) -> List[List[float]]:
    if _HAS_NUMPY and isinstance(embeddings, np.ndarray):
        return embeddings[list(valid_indices)].astype(np.float64).tolist()
    return [[float(v) for v in embeddings[idx]] for idx in valid_indices]


def _standardize_matrix_py(x: List[List[float]]) -> List[List[float]]:
    n = len(x)
    if n == 0:
        return []
    d = len(x[0])
    means = [0.0] * d
    for row in x:
        for j in range(d):
            means[j] += row[j]
    means = [m / n for m in means]

    stds = [0.0] * d
    for row in x:
        for j in range(d):
            diff = row[j] - means[j]
            stds[j] += diff * diff
    stds = [math.sqrt(v / n) + 1e-8 for v in stds]

    return [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in x]


def _sq_dist_py(u: Sequence[float], v: Sequence[float]) -> float:
    s = 0.0
    for a, b in zip(u, v):
        diff = a - b
        s += diff * diff
    return s


def _dot_py(u: Sequence[float], v: Sequence[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def _l2_normalize_rows_py(x: List[List[float]]) -> List[List[float]]:
    out: List[List[float]] = []
    for row in x:
        norm = math.sqrt(sum(v * v for v in row))
        if norm <= 1e-12:
            out.append([0.0] * len(row))
        else:
            inv = 1.0 / norm
            out.append([v * inv for v in row])
    return out


def _fit_ridge_py(
    features: List[List[float]],
    y: Sequence[float],
    alpha: float = 1.0,
    unpenalized_last: bool = True,
) -> Tuple[List[float], List[float]]:
    """Fit ridge regression on [N, P] design matrix and return (weights, y_hat)."""
    n = len(features)
    p = len(features[0])
    inv_n = 1.0 / max(1, n)

    ata = [[0.0] * p for _ in range(p)]
    aty = [0.0] * p
    for row, yi in zip(features, y):
        for j in range(p):
            rj = row[j]
            if rj == 0.0:
                continue
            aty[j] += rj * yi
            ata_j = ata[j]
            for k in range(j, p):
                ata_j[k] += rj * row[k]

    for j in range(p):
        aty[j] *= inv_n
        for k in range(j, p):
            val = ata[j][k] * inv_n
            ata[j][k] = val
            ata[k][j] = val
        if not (unpenalized_last and j == p - 1):
            ata[j][j] += alpha

    w = _solve_linear_system_py(ata, aty)
    y_hat = [_dot_py(row, w) for row in features]
    return w, y_hat


def _r2_score(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    n = len(y_true)
    if n < 2:
        return 0.0
    mu = sum(y_true) / n
    ss_tot = sum((yi - mu) ** 2 for yi in y_true)
    if ss_tot <= 1e-12:
        return 0.0
    ss_res = sum((yi - pi) ** 2 for yi, pi in zip(y_true, y_pred))
    return 1.0 - (ss_res / ss_tot)


def _fallback_hash_embeddings(records: Sequence[Dict[str, Any]], dim: int = 32) -> List[List[float]]:
    """Deterministic char 4-gram feature-hashing embeddings when GPU features are absent."""
    rows: List[List[float]] = []
    for rec in records:
        text = f"{rec.get('language', '')} {rec.get('constraint_group', '')} {rec.get('prompt', '')}"
        vec = [0.0] * dim
        if len(text) < 4:
            grams = [text]
        else:
            grams = [text[i : i + 4] for i in range(0, min(len(text) - 3, 256))]
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=4).digest(), "little")
            idx = h % dim
            sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            vec = [v / norm for v in vec]
        rows.append(vec)
    return rows


def load_pool_and_features(
    pool_path: str | Path,
    features_path: Optional[str | Path] = None,
) -> Tuple[List[Dict[str, Any]], PoolFeatures]:
    """Load candidate_pool.jsonl and aligned features (.npz, .json, or hash fallback)."""
    records = read_jsonl(pool_path)
    n = len(records)
    if n == 0:
        raise ValueError(f"Empty candidate pool: {pool_path}")

    if features_path is None:
        return records, PoolFeatures(
            embeddings=_fallback_hash_embeddings(records, dim=32),
            token_lengths=[max(1, int(r.get("est_tokens", 1))) for r in records],
            response_nll=None,
            response_entropy=None,
            valid_mask=[True] * n,
        )

    fpath = Path(features_path)
    if fpath.suffix.lower() == ".json":
        payload = json.loads(fpath.read_text(encoding="utf-8"))
        embs = payload["last_hidden"]
        if len(embs) != n:
            raise ValueError(f"Feature length {len(embs)} != pool length {n}")
        token_lengths = [
            int(x) for x in payload.get("token_length", [r.get("est_tokens", 1) for r in records])
        ]
        nll_raw = payload.get("response_nll")
        ent_raw = payload.get("response_entropy")
        valid_raw = payload.get("valid_mask")
        return records, PoolFeatures(
            embeddings=np.asarray(embs, dtype=np.float32) if _HAS_NUMPY else embs,
            token_lengths=token_lengths,
            response_nll=[float(x) if _is_finite(x) else None for x in nll_raw] if nll_raw is not None else None,
            response_entropy=[float(x) if _is_finite(x) else None for x in ent_raw] if ent_raw is not None else None,
            valid_mask=[bool(v) for v in valid_raw] if valid_raw is not None else [True] * n,
        )

    if not _HAS_NUMPY:
        raise RuntimeError(
            f"Loading binary .npz features ({fpath}) requires numpy; pass a .json features file in stdlib-only mode."
        )

    with np.load(fpath) as data:
        embs = data["last_hidden"].astype(np.float32)
        if len(embs) != n:
            raise ValueError(f"Feature length {len(embs)} != pool length {n}")
        token_lengths = (
            [int(x) for x in data["token_length"].tolist()]
            if "token_length" in data
            else [max(1, int(r.get("est_tokens", 1))) for r in records]
        )
        nll_list = (
            [float(x) if _is_finite(x) else None for x in data["response_nll"].tolist()]
            if "response_nll" in data
            else None
        )
        ent_list = (
            [float(x) if _is_finite(x) else None for x in data["response_entropy"].tolist()]
            if "response_entropy" in data
            else None
        )
        valid_mask = (
            [bool(v) for v in data["valid_mask"].tolist()]
            if "valid_mask" in data
            else [True] * n
        )

    return records, PoolFeatures(
        embeddings=embs,
        token_lengths=token_lengths,
        response_nll=nll_list,
        response_entropy=ent_list,
        valid_mask=valid_mask,
    )


# ---------------------------------------------------------------------------
# Hierarchical Language x Constraint Floor Quota Allocation
# ---------------------------------------------------------------------------

def _record_group_key(rec: Dict[str, Any]) -> str:
    lang = str(rec.get("language", "unknown"))
    cg = str(rec.get("constraint_group", "general"))
    return str(rec.get("group_key") or f"{lang}::{cg}")


def _compute_hierarchical_group_quotas(
    records: Sequence[Dict[str, Any]],
    valid_indices: Sequence[int],
    token_lengths: Sequence[int],
    phase1_budget: int,
) -> Tuple[Dict[str, int], List[str]]:
    """Compute language-first, then constraint-group floor token targets.

    Protects low-resource languages from being crowded out by English's larger
    constraint diversity, while also protecting rare constraints within each language.
    Returns (group_token_floors, round_robin_group_order).
    """
    if phase1_budget <= 0 or not valid_indices:
        return {}, []

    lang_to_groups: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    group_avail_tokens: Dict[str, int] = defaultdict(int)
    lang_avail_tokens: Dict[str, int] = defaultdict(int)

    for idx in valid_indices:
        rec = records[idx]
        lang = str(rec.get("language", "unknown"))
        gkey = _record_group_key(rec)
        tok = max(1, int(token_lengths[idx]))
        lang_to_groups[lang][gkey].append(idx)
        group_avail_tokens[gkey] += tok
        lang_avail_tokens[lang] += tok

    languages = sorted(lang_to_groups.keys())
    if not languages:
        return {}, []

    # Step 1: Water-filling equal token allocation across languages
    lang_targets: Dict[str, int] = {lang: 0 for lang in languages}
    remaining = phase1_budget
    active = list(languages)
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active: List[str] = []
        spent = 0
        for lang in active:
            cap = lang_avail_tokens[lang] - lang_targets[lang]
            if cap <= 0:
                continue
            grant = min(share, cap, remaining - spent)
            if grant <= 0:
                continue
            lang_targets[lang] += grant
            spent += grant
            if lang_avail_tokens[lang] - lang_targets[lang] > 0:
                next_active.append(lang)
        if spent == 0:
            break
        remaining -= spent
        active = next_active

    # Step 2: Within each language, water-fill evenly across its constraint groups
    group_floors: Dict[str, int] = {}
    for lang in languages:
        groups = sorted(lang_to_groups[lang].keys())
        rem_l = lang_targets[lang]
        g_alloc = {g: 0 for g in groups}
        active_g = list(groups)
        while rem_l > 0 and active_g:
            share = max(1, rem_l // len(active_g))
            next_g: List[str] = []
            spent = 0
            for g in active_g:
                cap = group_avail_tokens[g] - g_alloc[g]
                if cap <= 0:
                    continue
                grant = min(share, cap, rem_l - spent)
                if grant <= 0:
                    continue
                g_alloc[g] += grant
                spent += grant
                if group_avail_tokens[g] - g_alloc[g] > 0:
                    next_g.append(g)
            if spent == 0:
                break
            rem_l -= spent
            active_g = next_g
        group_floors.update(g_alloc)

    # Round-robin order interleaved across languages (so every language gets 1st pick first)
    per_lang_queues = [sorted(lang_to_groups[lang].keys()) for lang in languages]
    rr_groups: List[str] = []
    max_q = max(len(q) for q in per_lang_queues)
    for depth in range(max_q):
        for q in per_lang_queues:
            if depth < len(q):
                rr_groups.append(q[depth])

    return group_floors, rr_groups


# ---------------------------------------------------------------------------
# Quasi-Linear Kernel Scorer (NumPy + Pure-Python Stdlib Dual Backend)
# ---------------------------------------------------------------------------

def _fit_ql_components_numpy(
    x_raw: Any,
    y_target: Any,
    nll_vals: Optional[Sequence[Optional[float]]],
    ent_vals: Optional[Sequence[Optional[float]]],
    seed: int,
    ridge_alpha: float = 1.0,
    ql_local_dim: int = 8,
) -> Dict[str, Any]:
    n, d = x_raw.shape
    mu = x_raw.mean(axis=0, keepdims=True)
    sd = x_raw.std(axis=0, keepdims=True) + 1e-8
    X = (x_raw - mu) / sd

    y_std = (y_target - y_target.mean()) / (y_target.std() + 1e-8)

    # 1. Global Linear Ridge: y_global = w0^T x + b0
    Xb = np.concatenate([X, np.ones((n, 1), dtype=np.float64)], axis=1)
    gram_g = (Xb.T @ Xb) / max(1, n)
    reg_g = np.eye(d + 1, dtype=np.float64) * ridge_alpha
    reg_g[-1, -1] = 0.0
    rhs_g = (Xb.T @ y_std) / max(1, n)
    w_global = np.linalg.solve(gram_g + reg_g, rhs_g)
    y_global = Xb @ w_global

    # 2. Deterministic farthest-point RBF anchors
    num_anchors = min(n, min(24, max(4, n // 20)))
    rng = random.Random(seed)
    anchor_ids = [rng.randrange(n)]
    min_d2 = np.sum((X - X[anchor_ids[0]]) ** 2, axis=1)
    while len(anchor_ids) < num_anchors:
        min_d2[anchor_ids[-1]] = -1.0
        nxt = int(np.argmax(min_d2))
        if nxt in anchor_ids:
            break
        anchor_ids.append(nxt)
        min_d2 = np.minimum(min_d2, np.sum((X - X[nxt]) ** 2, axis=1))

    anchors = X[anchor_ids]
    dist2 = np.sum((X[:, None, :] - anchors[None, :, :]) ** 2, axis=2)  # [N, M]
    pos_d2 = dist2[dist2 > 1e-12]
    sigma2 = float(np.median(pos_d2)) if pos_d2.size > 0 else 1.0
    sigma2 = max(sigma2, 1e-6)
    sigma = math.sqrt(sigma2)

    logits = -dist2 / (2.0 * sigma2)
    logits -= logits.max(axis=1, keepdims=True)
    phi = np.exp(logits)
    phi /= phi.sum(axis=1, keepdims=True) + 1e-12

    # 3. Top-k_proj principal coordinates z(x) for exact quasi-linear slopes
    k_proj = min(ql_local_dim, d)
    if k_proj > 0 and n > 1:
        cov = (X.T @ X) / max(1, n)
        eigvals, eigvecs = np.linalg.eigh(cov)
        top_idx = np.argsort(eigvals)[::-1][:k_proj]
        Z = X @ eigvecs[:, top_idx]
        Z = (Z - Z.mean(axis=0, keepdims=True)) / (Z.std(axis=0, keepdims=True) + 1e-8)
    else:
        Z = np.zeros((n, 0), dtype=np.float64)

    # Exact quasi-linear design: [x, phi_a(x), phi_a(x) * z_j(x)]
    m_actual = phi.shape[1]
    if k_proj > 0:
        interactions = (phi[:, :, None] * Z[:, None, :]).reshape(n, m_actual * k_proj)
        Psi = np.concatenate([X, phi, interactions], axis=1)
    else:
        Psi = np.concatenate([X, phi], axis=1)

    p_ql = Psi.shape[1]
    gram_ql = (Psi.T @ Psi) / max(1, n)
    reg_ql = np.eye(p_ql, dtype=np.float64) * ridge_alpha
    rhs_ql = (Psi.T @ y_std) / max(1, n)
    w_ql = np.linalg.solve(gram_ql + reg_ql, rhs_ql)
    y_ql = Psi @ w_ql

    # 4. Component computation
    disagreement_raw = np.abs(y_ql - y_global).tolist()
    disagreement = _minmax_norm(disagreement_raw)

    has_nll = nll_vals is not None and all(_is_finite(v) for v in nll_vals)
    has_ent = ent_vals is not None and all(_is_finite(v) for v in ent_vals)
    if has_ent and has_nll:
        nll_norm = _minmax_norm([float(v) for v in nll_vals])  # type: ignore[arg-type]
        ent_norm = _minmax_norm([float(v) for v in ent_vals])  # type: ignore[arg-type]
        uncertainty = [0.5 * e + 0.5 * l for e, l in zip(ent_norm, nll_norm)]
    elif has_ent:
        uncertainty = _minmax_norm([float(v) for v in ent_vals])  # type: ignore[arg-type]
    else:
        uncertainty = _minmax_norm(np.abs(y_std - y_global).tolist())

    return {
        "X_std": X,
        "uncertainty_global": uncertainty,
        "disagreement_local": disagreement,
        "num_anchors": m_actual,
        "sigma": round(sigma, 6),
        "global_ridge_r2": round(_r2_score(y_std.tolist(), y_global.tolist()), 6),
        "ql_ridge_r2": round(_r2_score(y_std.tolist(), y_ql.tolist()), 6),
        "ql_design_dim": int(p_ql),
        "ql_local_dim": int(k_proj),
    }


def _fit_ql_components_py(
    x_raw: List[List[float]],
    y_target: List[float],
    nll_vals: Optional[Sequence[Optional[float]]],
    ent_vals: Optional[Sequence[Optional[float]]],
    seed: int,
    ridge_alpha: float = 1.0,
    ql_local_dim: int = 8,
) -> Dict[str, Any]:
    n = len(x_raw)
    d = len(x_raw[0])
    X = _standardize_matrix_py(x_raw)
    y_std = _zscore_list(y_target)

    # 1. Global Linear Ridge: y_global = w0^T x + b0
    Xb = [row + [1.0] for row in X]
    _, y_global = _fit_ridge_py(Xb, y_std, alpha=ridge_alpha, unpenalized_last=True)

    # 2. Deterministic farthest-point RBF anchors
    num_anchors = min(n, min(24, max(4, n // 20)))
    rng = random.Random(seed)
    anchor_ids = [rng.randrange(n)]
    min_d2 = [_sq_dist_py(X[i], X[anchor_ids[0]]) for i in range(n)]
    while len(anchor_ids) < num_anchors:
        min_d2[anchor_ids[-1]] = -1.0
        nxt = max(range(n), key=lambda idx: min_d2[idx])
        if nxt in anchor_ids:
            break
        anchor_ids.append(nxt)
        ax = X[nxt]
        for i in range(n):
            d2 = _sq_dist_py(X[i], ax)
            if d2 < min_d2[i]:
                min_d2[i] = d2

    anchors = [X[i] for i in anchor_ids]
    m_actual = len(anchors)
    dist2: List[List[float]] = []
    pos_d2: List[float] = []
    for i in range(n):
        xi = X[i]
        row_d2 = [_sq_dist_py(xi, c) for c in anchors]
        dist2.append(row_d2)
        for val in row_d2:
            if val > 1e-12:
                pos_d2.append(val)

    sigma2 = statistics.median(pos_d2) if pos_d2 else 1.0
    sigma2 = max(float(sigma2), 1e-6)
    sigma = math.sqrt(sigma2)
    inv_2s2 = 1.0 / (2.0 * sigma2)

    phi: List[List[float]] = []
    for row_d2 in dist2:
        logits = [-val * inv_2s2 for val in row_d2]
        max_l = max(logits)
        exps = [math.exp(l - max_l) for l in logits]
        s = sum(exps) + 1e-12
        phi.append([e / s for e in exps])

    # 3. Leading coordinates z(x) (capped slightly in pure Python for O(P^3) speed)
    k_proj = min(ql_local_dim, d)
    if d + m_actual + m_actual * k_proj > 120:
        k_proj = max(1, min(k_proj, (120 - d - m_actual) // max(1, m_actual)))

    # Select top-k_proj coordinates ranked by correlation with global residual
    residuals = [abs(yi - gi) for yi, gi in zip(y_std, y_global)]
    res_mu = sum(residuals) / max(1, n)
    coord_scores: List[Tuple[float, int]] = []
    for j in range(d):
        cov = abs(sum(X[i][j] * (residuals[i] - res_mu) for i in range(n)))
        coord_scores.append((cov, j))
    coord_scores.sort(key=lambda pair: (-pair[0], pair[1]))
    top_coords = [j for _, j in coord_scores[:k_proj]]

    Psi: List[List[float]] = []
    for i in range(n):
        xi = X[i]
        pi = phi[i]
        zi = [xi[j] for j in top_coords]
        inter = [pa * zj for pa in pi for zj in zi]
        Psi.append(xi + pi + inter)

    _, y_ql = _fit_ridge_py(Psi, y_std, alpha=ridge_alpha, unpenalized_last=False)

    disagreement = _minmax_norm([abs(ql - gl) for ql, gl in zip(y_ql, y_global)])

    has_nll = nll_vals is not None and all(_is_finite(v) for v in nll_vals)
    has_ent = ent_vals is not None and all(_is_finite(v) for v in ent_vals)
    if has_ent and has_nll:
        nll_norm = _minmax_norm([float(v) for v in nll_vals])  # type: ignore[arg-type]
        ent_norm = _minmax_norm([float(v) for v in ent_vals])  # type: ignore[arg-type]
        uncertainty = [0.5 * e + 0.5 * l for e, l in zip(ent_norm, nll_norm)]
    elif has_ent:
        uncertainty = _minmax_norm([float(v) for v in ent_vals])  # type: ignore[arg-type]
    else:
        uncertainty = _minmax_norm([abs(yi - gi) for yi, gi in zip(y_std, y_global)])

    return {
        "X_std": X,
        "uncertainty_global": uncertainty,
        "disagreement_local": disagreement,
        "num_anchors": m_actual,
        "sigma": round(sigma, 6),
        "global_ridge_r2": round(_r2_score(y_std, y_global), 6),
        "ql_ridge_r2": round(_r2_score(y_std, y_ql), 6),
        "ql_design_dim": len(Psi[0]),
        "ql_local_dim": int(k_proj),
    }


# ---------------------------------------------------------------------------
# Core Selection Algorithms (All 7 Methods)
# ---------------------------------------------------------------------------

def _select_full(valid_indices: Sequence[int]) -> Tuple[List[int], Dict[str, Any]]:
    return list(valid_indices), {"note": "all valid candidates selected"}


def _select_random(
    valid_indices: Sequence[int],
    token_lengths: Sequence[int],
    budget_tokens: int,
    seed: int,
) -> Tuple[List[int], Dict[str, Any]]:
    rng = random.Random(seed)
    order = list(valid_indices)
    rng.shuffle(order)
    selected: List[int] = []
    remaining = budget_tokens
    for idx in order:
        tok = token_lengths[idx]
        if tok <= remaining:
            selected.append(idx)
            remaining -= tok
            if remaining <= 0:
                break
    return selected, {"remaining_budget_tokens": remaining}


def _select_random_quota(
    records: Sequence[Dict[str, Any]],
    valid_indices: Sequence[int],
    token_lengths: Sequence[int],
    budget_tokens: int,
    seed: int,
    quota_fraction: float = 0.5,
) -> Tuple[List[int], Dict[str, Any]]:
    rng = random.Random(seed)
    phase1_budget = int(budget_tokens * quota_fraction)
    group_floors, rr_groups = _compute_hierarchical_group_quotas(
        records, valid_indices, token_lengths, phase1_budget
    )

    by_group: Dict[str, List[int]] = defaultdict(list)
    for idx in valid_indices:
        by_group[_record_group_key(records[idx])].append(idx)
    for g in by_group:
        rng.shuffle(by_group[g])

    selected: List[int] = []
    selected_set: Set[int] = set()
    remaining = budget_tokens
    group_spent: Dict[str, int] = defaultdict(int)
    group_count: Dict[str, int] = defaultdict(int)
    group_cursor: Dict[str, int] = defaultdict(int)

    # Phase 1: Round-robin hierarchical language x constraint floor quotas
    progressed = True
    while progressed and remaining > 0:
        progressed = False
        for g in rr_groups:
            floor = group_floors.get(g, 0)
            if group_count[g] > 0 and group_spent[g] >= floor:
                continue
            max_tok = remaining if group_count[g] == 0 else min(remaining, floor - group_spent[g])
            if max_tok <= 0:
                continue
            cand_list = by_group[g]
            cur = group_cursor[g]
            picked = None
            while cur < len(cand_list):
                idx = cand_list[cur]
                cur += 1
                tok = token_lengths[idx]
                if idx in selected_set or tok > max_tok:
                    continue
                picked = idx
                break
            group_cursor[g] = cur
            if picked is not None:
                selected.append(picked)
                selected_set.add(picked)
                tok = token_lengths[picked]
                remaining -= tok
                group_spent[g] += tok
                group_count[g] += 1
                progressed = True
                if remaining <= 0:
                    break

    phase1_count = len(selected)

    # Phase 2: Uniform random fill of remaining token budget
    rest = [idx for idx in valid_indices if idx not in selected_set]
    rng.shuffle(rest)
    for idx in rest:
        tok = token_lengths[idx]
        if tok <= remaining:
            selected.append(idx)
            selected_set.add(idx)
            remaining -= tok
            if remaining <= 0:
                break

    return selected, {
        "quota_fraction": quota_fraction,
        "phase1_count": phase1_count,
        "phase2_count": len(selected) - phase1_count,
        "remaining_budget_tokens": remaining,
    }


def _select_length_top(
    records: Sequence[Dict[str, Any]],
    valid_indices: Sequence[int],
    token_lengths: Sequence[int],
    budget_tokens: int,
) -> Tuple[List[int], Dict[str, Any]]:
    order = sorted(
        valid_indices,
        key=lambda i: (-token_lengths[i], -int(records[i].get("char_len", 0)), i),
    )
    selected: List[int] = []
    remaining = budget_tokens
    for idx in order:
        tok = token_lengths[idx]
        if tok <= remaining:
            selected.append(idx)
            remaining -= tok
            if remaining <= 0:
                break
    return selected, {"remaining_budget_tokens": remaining}


def _select_kcenter(
    records: Sequence[Dict[str, Any]],
    valid_indices: Sequence[int],
    embeddings: Any,
    token_lengths: Sequence[int],
    budget_tokens: int,
    seed: int,
) -> Tuple[List[int], Dict[str, Any]]:
    rng = random.Random(seed)
    n_valid = len(valid_indices)
    if n_valid == 0 or budget_tokens <= 0:
        return [], {"remaining_budget_tokens": budget_tokens}

    use_np = _HAS_NUMPY and isinstance(embeddings, np.ndarray)
    X: Any = None
    min_d2: Any = None
    sel_mask_np: Any = None
    toks_np: Any = None
    X_py: List[List[float]] = []
    min_d2_py: List[float] = []
    if use_np:
        X = embeddings[list(valid_indices)].astype(np.float64)
        min_d2 = np.full((n_valid,), np.inf, dtype=np.float64)
        sel_mask_np = np.zeros((n_valid,), dtype=np.bool_)
        toks_np = np.asarray([token_lengths[i] for i in valid_indices], dtype=np.int64)
    else:
        X_py = _as_py_matrix(embeddings, valid_indices)
        min_d2_py = [float("inf")] * n_valid

    # Build round-robin group seeding order (1 seed per language x constraint group)
    _, rr_groups = _compute_hierarchical_group_quotas(
        records, valid_indices, token_lengths, max(1, budget_tokens)
    )
    group_to_local: Dict[str, List[int]] = defaultdict(list)
    for loc_i, orig_i in enumerate(valid_indices):
        group_to_local[_record_group_key(records[orig_i])].append(loc_i)

    selected_local: List[int] = []
    selected_mask = [False] * n_valid
    remaining = budget_tokens

    def _add_local(loc_i: int) -> None:
        nonlocal remaining, min_d2
        selected_local.append(loc_i)
        selected_mask[loc_i] = True
        remaining -= token_lengths[valid_indices[loc_i]]
        if use_np:
            sel_mask_np[loc_i] = True
            d2 = np.sum((X - X[loc_i]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2)
            min_d2[loc_i] = -1.0
        else:
            ref = X_py[loc_i]
            for j in range(n_valid):
                if not selected_mask[j]:
                    d2 = _sq_dist_py(X_py[j], ref)
                    if d2 < min_d2_py[j]:
                        min_d2_py[j] = d2
            min_d2_py[loc_i] = -1.0

    # Phase 1: Seed 1 point per language x constraint group (fitting budget)
    for g in rr_groups:
        if remaining <= 0:
            break
        fitting = [
            loc_i
            for loc_i in group_to_local[g]
            if not selected_mask[loc_i] and token_lengths[valid_indices[loc_i]] <= remaining
        ]
        if fitting:
            _add_local(rng.choice(fitting))

    seed_count = len(selected_local)

    # If no seed fit yet, try shortest fitting point
    if not selected_local:
        fitting_all = [loc_i for loc_i in range(n_valid) if token_lengths[valid_indices[loc_i]] <= remaining]
        if fitting_all:
            _add_local(rng.choice(fitting_all))

    # Phase 2: Greedy farthest-point under remaining token budget
    while remaining > 0:
        if use_np:
            eligible = (~sel_mask_np) & (toks_np <= remaining)
            if not np.any(eligible):
                break
            cand_idx = np.flatnonzero(eligible)
            best_loc = int(cand_idx[int(np.argmax(min_d2[cand_idx]))])
        else:
            best_loc = -1
            best_dist = -1.0
            for loc_i in range(n_valid):
                if selected_mask[loc_i] or token_lengths[valid_indices[loc_i]] > remaining:
                    continue
                val = min_d2_py[loc_i]
                if val > best_dist:
                    best_dist = val
                    best_loc = loc_i
            if best_loc < 0:
                break
        _add_local(best_loc)

    selected = [valid_indices[loc_i] for loc_i in selected_local]
    return selected, {
        "seed_count": seed_count,
        "greedy_count": len(selected) - seed_count,
        "remaining_budget_tokens": remaining,
    }


def _select_lang_separability(
    records: Sequence[Dict[str, Any]],
    valid_indices: Sequence[int],
    embeddings: Any,
    token_lengths: Sequence[int],
    budget_tokens: int,
    quota_fraction: float = 0.5,
) -> Tuple[List[int], Dict[str, Any]]:
    """LangGPS-inspired language-separability cosine margin + language quotas."""
    n_valid = len(valid_indices)
    if n_valid == 0 or budget_tokens <= 0:
        return [], {"remaining_budget_tokens": budget_tokens}

    langs = [str(records[orig_i].get("language", "unknown")) for orig_i in valid_indices]
    lang_to_locals: Dict[str, List[int]] = defaultdict(list)
    for loc_i, lang in enumerate(langs):
        lang_to_locals[lang].append(loc_i)
    unique_langs = sorted(lang_to_locals.keys())

    use_np = _HAS_NUMPY and isinstance(embeddings, np.ndarray)
    margins: List[float] = [0.0] * n_valid

    if use_np:
        X = embeddings[list(valid_indices)].astype(np.float64)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        Xn = X / np.maximum(norms, 1e-12)

        centroids = {}
        for lang in unique_langs:
            c = Xn[lang_to_locals[lang]].mean(axis=0)
            cn = float(np.linalg.norm(c))
            centroids[lang] = c / max(cn, 1e-12)

        C_mat = np.stack([centroids[lang] for lang in unique_langs], axis=0)  # [L, D]
        sims = Xn @ C_mat.T  # [N, L]
        lang_to_col = {lang: col for col, lang in enumerate(unique_langs)}
        for loc_i, lang in enumerate(langs):
            own_col = lang_to_col[lang]
            own_sim = float(sims[loc_i, own_col])
            if len(unique_langs) > 1:
                other_max = float(
                    max(sims[loc_i, c] for c in range(len(unique_langs)) if c != own_col)
                )
            else:
                other_max = 0.0
            margins[loc_i] = own_sim - other_max
    else:
        Xn_py = _l2_normalize_rows_py(_as_py_matrix(embeddings, valid_indices))
        d = len(Xn_py[0])
        centroids_py: Dict[str, List[float]] = {}
        for lang in unique_langs:
            members = lang_to_locals[lang]
            c = [0.0] * d
            for loc_i in members:
                row = Xn_py[loc_i]
                for j in range(d):
                    c[j] += row[j]
            norm = math.sqrt(sum(v * v for v in c))
            centroids_py[lang] = [v / max(norm, 1e-12) for v in c]

        for loc_i, lang in enumerate(langs):
            xi = Xn_py[loc_i]
            own_sim = _dot_py(xi, centroids_py[lang])
            if len(unique_langs) > 1:
                other_max = max(
                    _dot_py(xi, centroids_py[other])
                    for other in unique_langs
                    if other != lang
                )
            else:
                other_max = 0.0
            margins[loc_i] = own_sim - other_max

    # Language-balanced quotas (Phase 1) + global highest margin (Phase 2)
    phase1_budget = int(budget_tokens * quota_fraction)
    lang_avail = {
        lang: sum(token_lengths[valid_indices[loc_i]] for loc_i in lang_to_locals[lang])
        for lang in unique_langs
    }
    lang_floors: Dict[str, int] = {lang: 0 for lang in unique_langs}
    rem = phase1_budget
    active = list(unique_langs)
    while rem > 0 and active:
        share = max(1, rem // len(active))
        next_active: List[str] = []
        spent = 0
        for lang in active:
            cap = lang_avail[lang] - lang_floors[lang]
            if cap <= 0:
                continue
            grant = min(share, cap, rem - spent)
            if grant <= 0:
                continue
            lang_floors[lang] += grant
            spent += grant
            if lang_avail[lang] - lang_floors[lang] > 0:
                next_active.append(lang)
        if spent == 0:
            break
        rem -= spent
        active = next_active

    ranked_by_lang = {
        lang: sorted(lang_to_locals[lang], key=lambda loc_i: (-margins[loc_i], valid_indices[loc_i]))
        for lang in unique_langs
    }

    selected_local: List[int] = []
    selected_mask = [False] * n_valid
    remaining = budget_tokens
    lang_spent: Dict[str, int] = defaultdict(int)
    lang_count: Dict[str, int] = defaultdict(int)
    lang_cursor: Dict[str, int] = defaultdict(int)

    # Phase 1: Round-robin per language by descending separability margin
    progressed = True
    while progressed and remaining > 0:
        progressed = False
        for lang in unique_langs:
            floor = lang_floors[lang]
            if lang_count[lang] > 0 and lang_spent[lang] >= floor:
                continue
            max_tok = remaining if lang_count[lang] == 0 else min(remaining, floor - lang_spent[lang])
            if max_tok <= 0:
                continue
            cands = ranked_by_lang[lang]
            cur = lang_cursor[lang]
            picked = None
            while cur < len(cands):
                loc_i = cands[cur]
                cur += 1
                tok = token_lengths[valid_indices[loc_i]]
                if selected_mask[loc_i] or tok > max_tok:
                    continue
                picked = loc_i
                break
            lang_cursor[lang] = cur
            if picked is not None:
                selected_local.append(picked)
                selected_mask[picked] = True
                tok = token_lengths[valid_indices[picked]]
                remaining -= tok
                lang_spent[lang] += tok
                lang_count[lang] += 1
                progressed = True
                if remaining <= 0:
                    break

    phase1_count = len(selected_local)

    # Phase 2: Global highest separability margin under remaining token budget
    global_order = sorted(range(n_valid), key=lambda loc_i: (-margins[loc_i], valid_indices[loc_i]))
    for loc_i in global_order:
        if selected_mask[loc_i]:
            continue
        tok = token_lengths[valid_indices[loc_i]]
        if tok <= remaining:
            selected_local.append(loc_i)
            selected_mask[loc_i] = True
            remaining -= tok
            if remaining <= 0:
                break

    selected = [valid_indices[loc_i] for loc_i in selected_local]
    sel_margins = [margins[loc_i] for loc_i in selected_local]
    return selected, {
        "quota_fraction": quota_fraction,
        "phase1_count": phase1_count,
        "phase2_count": len(selected) - phase1_count,
        "mean_margin_pool": round(sum(margins) / n_valid, 6),
        "mean_margin_selected": round(sum(sel_margins) / max(1, len(sel_margins)), 6),
        "remaining_budget_tokens": remaining,
    }


def _select_ql(
    records: Sequence[Dict[str, Any]],
    valid_indices: Sequence[int],
    features: PoolFeatures,
    budget_tokens: int,
    seed: int,
    ablate: str = "none",
    quota_fraction: float = 0.5,
    w_u: float = 0.35,
    w_d: float = 0.40,
    w_c: float = 0.25,
    ridge_alpha: float = 1.0,
    ql_local_dim: int = 8,
) -> Tuple[List[int], Dict[str, Any]]:
    """Quasi-Linear Kernel Coreset Selection with dynamic coverage & CCF-A ablations."""
    if ablate not in QL_ABLATION_MODES:
        raise ValueError(f"Unknown ablation mode '{ablate}'. Valid: {QL_ABLATION_MODES}")

    n_valid = len(valid_indices)
    if n_valid == 0 or budget_tokens <= 0:
        return [], {"ablation": ablate, "remaining_budget_tokens": budget_tokens}

    # Resolve target difficulty y: response_nll -> response_entropy -> token_length proxy
    nll_sub = (
        [features.response_nll[i] for i in valid_indices]
        if features.response_nll is not None
        else None
    )
    ent_sub = (
        [features.response_entropy[i] for i in valid_indices]
        if features.response_entropy is not None
        else None
    )

    if nll_sub is not None and all(_is_finite(v) for v in nll_sub):
        y_vals = [float(v) for v in nll_sub]  # type: ignore[arg-type]
        target_source = "response_nll"
    elif ent_sub is not None and all(_is_finite(v) for v in ent_sub):
        y_vals = [float(v) for v in ent_sub]  # type: ignore[arg-type]
        target_source = "response_entropy"
    else:
        y_vals = [float(features.token_lengths[i]) for i in valid_indices]
        target_source = "token_length_proxy"

    use_np = _HAS_NUMPY and isinstance(features.embeddings, np.ndarray)
    if use_np:
        x_raw = features.embeddings[list(valid_indices)].astype(np.float64)
        ql_info = _fit_ql_components_numpy(
            x_raw=x_raw,
            y_target=np.asarray(y_vals, dtype=np.float64),
            nll_vals=nll_sub,
            ent_vals=ent_sub,
            seed=seed,
            ridge_alpha=ridge_alpha,
            ql_local_dim=ql_local_dim,
        )
        X_std = ql_info["X_std"]
    else:
        x_raw_py = _as_py_matrix(features.embeddings, valid_indices)
        ql_info = _fit_ql_components_py(
            x_raw=x_raw_py,
            y_target=y_vals,
            nll_vals=nll_sub,
            ent_vals=ent_sub,
            seed=seed,
            ridge_alpha=ridge_alpha,
            ql_local_dim=ql_local_dim,
        )
        X_std_py: List[List[float]] = ql_info["X_std"]

    unc: List[float] = ql_info["uncertainty_global"]
    dis: List[float] = ql_info["disagreement_local"]

    # Apply ablation overrides cleanly
    eff_w_u = 0.0 if ablate == "no_uncertainty" else float(w_u)
    eff_w_d = 0.0 if ablate == "no_local" else float(w_d)
    eff_w_c = 0.0 if ablate == "no_coverage" else float(w_c)
    use_quota = ablate != "no_quota"

    static_scores = [eff_w_u * u + eff_w_d * d for u, d in zip(unc, dis)]

    # Dynamic minimum squared distance in standardized embedding space
    init_d2: Any = None
    min_d2: Any = None
    sel_mask_np: Any = None
    toks_np: Any = None
    static_np: Any = None
    init_d2_py: List[float] = []
    min_d2_py: List[float] = []
    if use_np:
        centroid = X_std.mean(axis=0, keepdims=True)
        init_d2 = np.sum((X_std - centroid) ** 2, axis=1)
        min_d2 = np.full((n_valid,), np.inf, dtype=np.float64)
        sel_mask_np = np.zeros((n_valid,), dtype=np.bool_)
        toks_np = np.asarray([features.token_lengths[i] for i in valid_indices], dtype=np.int64)
        static_np = np.asarray(static_scores, dtype=np.float64)
    else:
        dim = len(X_std_py[0])
        centroid_py = [sum(row[j] for row in X_std_py) / n_valid for j in range(dim)]
        init_d2_py = [_sq_dist_py(row, centroid_py) for row in X_std_py]
        min_d2_py = [float("inf")] * n_valid

    selected_local: List[int] = []
    selected_mask = [False] * n_valid
    selected_cov_gains: List[float] = []
    remaining = budget_tokens
    toks = features.token_lengths

    def _current_cov_gains(candidate_locals: Sequence[int]) -> Dict[int, float]:
        if eff_w_c == 0.0 or not candidate_locals:
            return {}
        if not selected_local:
            if use_np:
                vals = [float(init_d2[i]) for i in candidate_locals]
            else:
                vals = [init_d2_py[i] for i in candidate_locals]
        else:
            if use_np:
                vals = [float(min_d2[i]) for i in candidate_locals]
            else:
                vals = [min_d2_py[i] for i in candidate_locals]
        hi = max(vals)
        lo = min(vals)
        span = hi - lo
        if span <= 1e-12:
            return {i: 0.0 for i in candidate_locals}
        return {i: (v - lo) / span for i, v in zip(candidate_locals, vals)}

    def _pick_best(candidate_locals: Sequence[int], max_tok: int) -> Optional[int]:
        fitting = [
            loc_i
            for loc_i in candidate_locals
            if not selected_mask[loc_i] and toks[valid_indices[loc_i]] <= max_tok
        ]
        if not fitting:
            return None
        if eff_w_c == 0.0:
            best = max(fitting, key=lambda loc_i: (static_scores[loc_i], -valid_indices[loc_i]))
            selected_cov_gains.append(0.0)
            return best
        cov_map = _current_cov_gains(fitting)
        best = max(
            fitting,
            key=lambda loc_i: (
                static_scores[loc_i] + eff_w_c * cov_map.get(loc_i, 0.0),
                -valid_indices[loc_i],
            ),
        )
        selected_cov_gains.append(cov_map.get(best, 0.0))
        return best

    def _commit_local(loc_i: int) -> None:
        nonlocal remaining, min_d2
        selected_local.append(loc_i)
        selected_mask[loc_i] = True
        remaining -= toks[valid_indices[loc_i]]
        if use_np:
            sel_mask_np[loc_i] = True
        if eff_w_c != 0.0:
            if use_np:
                d2 = np.sum((X_std - X_std[loc_i]) ** 2, axis=1)
                min_d2 = np.minimum(min_d2, d2)
                min_d2[loc_i] = -1.0
            else:
                ref = X_std_py[loc_i]
                for j in range(n_valid):
                    if not selected_mask[j]:
                        d2 = _sq_dist_py(X_std_py[j], ref)
                        if d2 < min_d2_py[j]:
                            min_d2_py[j] = d2
                min_d2_py[loc_i] = -1.0

    # Phase 1: Hierarchical language x constraint floor quotas
    if use_quota and quota_fraction > 0.0:
        phase1_budget = int(budget_tokens * quota_fraction)
        group_floors, rr_groups = _compute_hierarchical_group_quotas(
            records, valid_indices, toks, phase1_budget
        )
        group_to_locals: Dict[str, List[int]] = defaultdict(list)
        for loc_i, orig_i in enumerate(valid_indices):
            group_to_locals[_record_group_key(records[orig_i])].append(loc_i)

        group_spent: Dict[str, int] = defaultdict(int)
        group_count: Dict[str, int] = defaultdict(int)

        progressed = True
        while progressed and remaining > 0:
            progressed = False
            for g in rr_groups:
                floor = group_floors.get(g, 0)
                if group_count[g] > 0 and group_spent[g] >= floor:
                    continue
                max_tok = remaining if group_count[g] == 0 else min(remaining, floor - group_spent[g])
                if max_tok <= 0:
                    continue
                picked = _pick_best(group_to_locals[g], max_tok=max_tok)
                if picked is not None:
                    _commit_local(picked)
                    group_spent[g] += toks[valid_indices[picked]]
                    group_count[g] += 1
                    progressed = True
                    if remaining <= 0:
                        break

    phase1_count = len(selected_local)

    # Phase 2: Global dynamic greedy fill under exact remaining token budget
    if eff_w_c == 0.0:
        # Static score fast path (no per-step distance update needed)
        rest_order = sorted(
            (loc_i for loc_i in range(n_valid) if not selected_mask[loc_i]),
            key=lambda loc_i: (-static_scores[loc_i], valid_indices[loc_i]),
        )
        for loc_i in rest_order:
            if toks[valid_indices[loc_i]] <= remaining:
                selected_cov_gains.append(0.0)
                _commit_local(loc_i)
                if remaining <= 0:
                    break
    elif use_np:
        while remaining > 0:
            eligible = (~sel_mask_np) & (toks_np <= remaining)
            if not np.any(eligible):
                break
            cand_idx = np.flatnonzero(eligible)
            d_vals = init_d2[cand_idx] if not selected_local else min_d2[cand_idx]
            lo = float(d_vals.min())
            hi = float(d_vals.max())
            span = hi - lo
            cov_norm = (d_vals - lo) / span if span > 1e-12 else np.zeros_like(d_vals)
            tot = static_np[cand_idx] + eff_w_c * cov_norm
            pos = int(np.argmax(tot))
            best_loc = int(cand_idx[pos])
            selected_cov_gains.append(float(cov_norm[pos]))
            _commit_local(best_loc)
    else:
        all_locals = list(range(n_valid))
        while remaining > 0:
            picked = _pick_best(all_locals, max_tok=remaining)
            if picked is None:
                break
            _commit_local(picked)

    selected = [valid_indices[loc_i] for loc_i in selected_local]
    sel_unc = [unc[loc_i] for loc_i in selected_local]
    sel_dis = [dis[loc_i] for loc_i in selected_local]

    diagnostics: Dict[str, Any] = {
        "ablation": ablate,
        "target_source": target_source,
        "weights": {"w_u": eff_w_u, "w_d": eff_w_d, "w_c": eff_w_c},
        "quota_enabled": use_quota,
        "quota_fraction": quota_fraction if use_quota else 0.0,
        "phase1_count": phase1_count,
        "phase2_count": len(selected) - phase1_count,
        "num_anchors": ql_info["num_anchors"],
        "sigma": ql_info["sigma"],
        "global_ridge_r2": ql_info["global_ridge_r2"],
        "ql_ridge_r2": ql_info["ql_ridge_r2"],
        "ql_design_dim": ql_info["ql_design_dim"],
        "ql_local_dim": ql_info["ql_local_dim"],
        "backend": "numpy" if use_np else "pure_python",
        "components": {
            "uncertainty_pool_mean": round(sum(unc) / n_valid, 6),
            "uncertainty_selected_mean": round(sum(sel_unc) / max(1, len(sel_unc)), 6),
            "disagreement_pool_mean": round(sum(dis) / n_valid, 6),
            "disagreement_selected_mean": round(sum(sel_dis) / max(1, len(sel_dis)), 6),
            "coverage_selected_mean": round(
                sum(selected_cov_gains) / max(1, len(selected_cov_gains)), 6
            ),
        },
        "remaining_budget_tokens": remaining,
    }
    return selected, diagnostics


# ---------------------------------------------------------------------------
# Unified Selection Dispatcher & Artifact Formatter
# ---------------------------------------------------------------------------

def run_selector(
    records: Sequence[Dict[str, Any]],
    features: PoolFeatures,
    method: str,
    budget_fraction: float = 0.125,
    budget_tokens: Optional[int] = None,
    seed: int = 42,
    ablate: str = "none",
    quota_fraction: float = 0.5,
    w_u: float = 0.35,
    w_d: float = 0.40,
    w_c: float = 0.25,
    ridge_alpha: float = 1.0,
    ql_local_dim: int = 8,
) -> Dict[str, Any]:
    """Run one selector method and return standardized selected_indices.json payload."""
    if method not in ALL_SELECTOR_METHODS:
        raise ValueError(f"Unknown selector method '{method}'. Valid: {ALL_SELECTOR_METHODS}")
    if ablate not in QL_ABLATION_MODES:
        raise ValueError(f"Unknown ablation mode '{ablate}'. Valid: {QL_ABLATION_MODES}")

    t0 = time.perf_counter()
    n = len(records)
    valid_mask = features.valid_mask if features.valid_mask is not None else [True] * n
    valid_indices = [
        i for i in range(n) if valid_mask[i] and int(features.token_lengths[i]) > 0
    ]
    token_lengths = [max(0, int(x)) for x in features.token_lengths]
    total_pool_tokens = sum(token_lengths[i] for i in valid_indices)

    if method == "full":
        resolved_budget_tokens = total_pool_tokens
        resolved_budget_fraction = 1.0
    elif budget_tokens is not None:
        resolved_budget_tokens = max(0, int(budget_tokens))
        resolved_budget_fraction = (
            resolved_budget_tokens / total_pool_tokens if total_pool_tokens > 0 else 0.0
        )
    else:
        resolved_budget_fraction = float(budget_fraction)
        resolved_budget_tokens = int(total_pool_tokens * resolved_budget_fraction)

    effective_ablation = ablate if method == "ql_select" else "none"

    if method == "full":
        selected_indices, diagnostics = _select_full(valid_indices)
    elif method == "random":
        selected_indices, diagnostics = _select_random(
            valid_indices, token_lengths, resolved_budget_tokens, seed
        )
    elif method == "random_quota":
        selected_indices, diagnostics = _select_random_quota(
            records, valid_indices, token_lengths, resolved_budget_tokens, seed, quota_fraction
        )
    elif method == "length_top":
        selected_indices, diagnostics = _select_length_top(
            records, valid_indices, token_lengths, resolved_budget_tokens
        )
    elif method == "kcenter":
        selected_indices, diagnostics = _select_kcenter(
            records, valid_indices, features.embeddings, token_lengths, resolved_budget_tokens, seed
        )
    elif method == "lang_separability":
        selected_indices, diagnostics = _select_lang_separability(
            records,
            valid_indices,
            features.embeddings,
            token_lengths,
            resolved_budget_tokens,
            quota_fraction,
        )
    elif method == "ql_select":
        selected_indices, diagnostics = _select_ql(
            records=records,
            valid_indices=valid_indices,
            features=features,
            budget_tokens=resolved_budget_tokens,
            seed=seed,
            ablate=effective_ablation,
            quota_fraction=quota_fraction,
            w_u=w_u,
            w_d=w_d,
            w_c=w_c,
            ridge_alpha=ridge_alpha,
            ql_local_dim=ql_local_dim,
        )
    else:  # pragma: no cover
        raise ValueError(f"Unhandled method: {method}")

    elapsed = time.perf_counter() - t0
    actual_tokens = sum(token_lengths[i] for i in selected_indices)

    if method != "full" and actual_tokens > resolved_budget_tokens:
        raise AssertionError(
            f"Selector '{method}' violated token budget: {actual_tokens} > {resolved_budget_tokens}"
        )

    lang_counts = Counter(str(records[i].get("language", "unknown")) for i in selected_indices)
    tier_counts = Counter(str(records[i].get("resource_tier", "unknown")) for i in selected_indices)
    cg_counts = Counter(str(records[i].get("constraint_group", "general")) for i in selected_indices)
    selected_ids = [str(records[i].get("id", f"row_{i}")) for i in selected_indices]

    return {
        "method": method,
        "ablation": effective_ablation,
        "seed": int(seed),
        "budget_fraction": round(resolved_budget_fraction, 6),
        "budget_tokens": int(resolved_budget_tokens),
        "total_pool_tokens": int(total_pool_tokens),
        "actual_selected_tokens": int(actual_tokens),
        "budget_utilization": round(
            actual_tokens / resolved_budget_tokens if resolved_budget_tokens > 0 else 0.0, 6
        ),
        "selected_count": len(selected_indices),
        "pool_valid_count": len(valid_indices),
        "selected_indices": [int(i) for i in selected_indices],
        "selected_ids": selected_ids,
        "language_counts": dict(sorted(lang_counts.items())),
        "resource_tier_counts": dict(sorted(tier_counts.items())),
        "constraint_group_counts": dict(sorted(cg_counts.items())),
        "selection_seconds": round(elapsed, 6),
        "diagnostics": diagnostics,
    }


def _budget_slug(budget_fraction: float, explicit_tokens: Optional[int]) -> str:
    if explicit_tokens is not None:
        return f"tok{explicit_tokens}"
    pct = f"{budget_fraction * 100:.2f}".rstrip("0").rstrip(".")
    return f"b{pct.replace('.', 'p')}pct"


def run_selection_suite(
    pool_path: str | Path,
    output_dir: str | Path,
    methods: Sequence[str],
    budgets: Sequence[float] = (0.05, 0.125, 0.25),
    budget_tokens: Optional[int] = None,
    seeds: Sequence[int] = (1, 7, 21),
    features_path: Optional[str | Path] = None,
    ablate: str = "none",
    quota_fraction: float = 0.5,
    w_u: float = 0.35,
    w_d: float = 0.40,
    w_c: float = 0.25,
    ridge_alpha: float = 1.0,
    ql_local_dim: int = 8,
) -> List[Dict[str, Any]]:
    """Run one or more selectors across budgets and seeds and persist JSON artifacts."""
    records, features = load_pool_and_features(pool_path, features_path)
    out_dir = ensure_dir(output_dir)

    expanded_methods: List[str] = []
    for m in methods:
        if m.strip().lower() == "all":
            for cand in ALL_SELECTOR_METHODS:
                if cand not in expanded_methods:
                    expanded_methods.append(cand)
        else:
            if m not in ALL_SELECTOR_METHODS:
                raise ValueError(f"Unknown method '{m}'. Valid: {ALL_SELECTOR_METHODS} or 'all'")
            if m not in expanded_methods:
                expanded_methods.append(m)

    budget_list = [None] if budget_tokens is not None else [float(b) for b in budgets]
    manifest_entries: List[Dict[str, Any]] = []

    for method in expanded_methods:
        method_budgets = [1.0] if method == "full" else budget_list
        method_seeds = list(seeds)

        for b_frac in method_budgets:
            for seed in method_seeds:
                result = run_selector(
                    records=records,
                    features=features,
                    method=method,
                    budget_fraction=1.0 if b_frac is None else b_frac,
                    budget_tokens=None if method == "full" else budget_tokens,
                    seed=seed,
                    ablate=ablate,
                    quota_fraction=quota_fraction,
                    w_u=w_u,
                    w_d=w_d,
                    w_c=w_c,
                    ridge_alpha=ridge_alpha,
                    ql_local_dim=ql_local_dim,
                )
                ablate_suffix = f"_{result['ablation']}" if result["ablation"] != "none" else ""
                b_slug = "full" if method == "full" else _budget_slug(
                    result["budget_fraction"], budget_tokens
                )
                run_name = f"{method}{ablate_suffix}_{b_slug}_s{seed}"
                run_dir = ensure_dir(out_dir / run_name)
                artifact_path = run_dir / "selected_indices.json"
                artifact_path.write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                manifest_entries.append(
                    {
                        "run_name": run_name,
                        "path": str(artifact_path),
                        "method": result["method"],
                        "ablation": result["ablation"],
                        "seed": result["seed"],
                        "budget_fraction": result["budget_fraction"],
                        "budget_tokens": result["budget_tokens"],
                        "actual_selected_tokens": result["actual_selected_tokens"],
                        "selected_count": result["selected_count"],
                        "selection_seconds": result["selection_seconds"],
                    }
                )

    manifest_path = out_dir / "selection_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest_entries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest_entries


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Run strict token-budgeted coreset selectors for MaXIFE LoRA SFT."
    )
    ap.add_argument("--pool", type=str, required=True, help="Path to candidate_pool.jsonl.")
    ap.add_argument(
        "--features",
        type=str,
        default=None,
        help="Optional path to features.npz (or .json). Uses deterministic hash fallback if omitted.",
    )
    ap.add_argument("--output-dir", type=str, required=True, help="Directory for selection artifacts.")
    ap.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["all"],
        help="One or more selector names, or 'all' for all 7 methods.",
    )
    ap.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        default=[0.05, 0.125, 0.25],
        help="Token budget fractions of total valid pool tokens.",
    )
    ap.add_argument(
        "--budget-tokens",
        type=int,
        default=None,
        help="Explicit token budget (overrides --budgets).",
    )
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 7, 21], help="Random seeds.")
    ap.add_argument(
        "--ablate",
        type=str,
        choices=list(QL_ABLATION_MODES),
        default="none",
        help="QL-Select ablation mode.",
    )
    ap.add_argument(
        "--quota-fraction",
        type=float,
        default=0.5,
        help="Fraction of token budget reserved for Phase 1 floor quotas.",
    )
    ap.add_argument("--w-u", type=float, default=0.35, help="QL-Select uncertainty weight.")
    ap.add_argument("--w-d", type=float, default=0.40, help="QL-Select local disagreement weight.")
    ap.add_argument("--w-c", type=float, default=0.25, help="QL-Select dynamic coverage weight.")
    ap.add_argument("--ridge-alpha", type=float, default=1.0, help="Ridge regularization strength.")
    ap.add_argument("--ql-local-dim", type=int, default=8, help="Local slope projection dimension k_proj.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    manifest = run_selection_suite(
        pool_path=args.pool,
        output_dir=args.output_dir,
        methods=args.methods,
        budgets=args.budgets,
        budget_tokens=args.budget_tokens,
        seeds=args.seeds,
        features_path=args.features,
        ablate=args.ablate,
        quota_fraction=args.quota_fraction,
        w_u=args.w_u,
        w_d=args.w_d,
        w_c=args.w_c,
        ridge_alpha=args.ridge_alpha,
        ql_local_dim=args.ql_local_dim,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
