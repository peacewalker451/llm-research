"""Statistical analysis, Pareto frontier, ACL LaTeX tables, and professor report generator.

Strictly pure Python standard library (zero numpy/scipy dependencies) so it
works identically on lightweight local laptops and Google Colab Pro+.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from maxife_lab.config import (
    ALL_11_CATEGORIES,
    MAXIFE_LANGUAGES,
    SEEN_IN_AYA_LANGUAGES,
    UNSEEN_TRANSFER_LANGUAGES,
    ensure_dir,
    is_cross_lingual_split,
    read_jsonl,
    split_base_language,
)

SEED_SUFFIX_RE = re.compile(r"(?:[_-]seed)(\d+)$", re.IGNORECASE)


def _mean(values: Sequence[float]) -> Optional[float]:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return None
    return sum(clean) / len(clean)


def _std(values: Sequence[float]) -> float:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if len(clean) <= 1:
        return 0.0
    return statistics.stdev(clean)


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def paired_bootstrap_test(
    scores_a: Union[Sequence[float], Mapping[str, float]],
    scores_b: Union[Sequence[float], Mapping[str, float]],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute paired bootstrap mean difference (b - a), 95% CI, and two-sided p-value.

    Accepts either equal-length sequences of per-prompt scores or two mappings
    keyed by prompt ID (aligned on sorted key intersection).

    Uses the null-centered paired bootstrap (Efron & Tibshirani) with
    Phipson-Smyth ``(1 + hits) / (n_boot + 1)`` smoothing so identical or
    zero-variance distributions behave accurately.
    """
    if isinstance(scores_a, Mapping) and isinstance(scores_b, Mapping):
        common_keys = sorted(set(scores_a.keys()) & set(scores_b.keys()))
        vals_a = [float(scores_a[k]) for k in common_keys]
        vals_b = [float(scores_b[k]) for k in common_keys]
    else:
        vals_a = [float(x) for x in scores_a]  # type: ignore[arg-type]
        vals_b = [float(x) for x in scores_b]  # type: ignore[arg-type]
        if len(vals_a) != len(vals_b):
            raise ValueError(
                f"paired_bootstrap_test requires equal lengths, got {len(vals_a)} vs {len(vals_b)}"
            )

    n = len(vals_a)
    if n == 0:
        raise ValueError("paired_bootstrap_test requires at least 1 paired observation.")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive.")

    mean_a = sum(vals_a) / n
    mean_b = sum(vals_b) / n
    diffs = [b - a for a, b in zip(vals_a, vals_b)]
    obs_diff = sum(diffs) / n
    centered = [d - obs_diff for d in diffs]

    rng = random.Random(seed)
    boot_diffs: List[float] = []
    extreme_count = 0
    abs_obs = abs(obs_diff)
    eps = 1e-12

    for _ in range(n_boot):
        s_diff = 0.0
        s_null = 0.0
        for _ in range(n):
            idx = rng.randrange(n)
            s_diff += diffs[idx]
            s_null += centered[idx]
        boot_mean = s_diff / n
        null_mean = s_null / n
        boot_diffs.append(boot_mean)
        if abs(null_mean) + eps >= abs_obs:
            extreme_count += 1

    boot_diffs.sort()
    ci_low = _percentile(boot_diffs, 0.025)
    ci_high = _percentile(boot_diffs, 0.975)
    p_value = (1 + extreme_count) / (n_boot + 1)

    return {
        "n": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_diff": obs_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "significant_05": p_value < 0.05,
        "significant_01": p_value < 0.01,
    }


def _extract_instruction_score(row: Mapping[str, Any], loose: bool = False) -> Optional[float]:
    if row.get("evaluated") is False:
        return None
    inst_scores = row.get("instruction_scores")
    if isinstance(inst_scores, Sequence) and not isinstance(inst_scores, (str, bytes)):
        vals: List[float] = []
        for item in inst_scores:
            if isinstance(item, Mapping):
                if item.get("skipped_model_based"):
                    continue
                if loose:
                    if item.get("loose") is not None:
                        vals.append(float(item["loose"]))
                    elif item.get("score") is not None:
                        vals.append(float(item["score"]))
                else:
                    if item.get("strict") is not None:
                        vals.append(float(item["strict"]))
                    elif item.get("score") is not None:
                        vals.append(1.0 if float(item["score"]) >= 0.99 else 0.0)
            elif isinstance(item, (int, float, bool)):
                vals.append(float(item))
        if vals:
            return sum(vals) / len(vals)
    elif isinstance(inst_scores, Mapping):
        vals = []
        for item in inst_scores.values():
            if isinstance(item, Mapping):
                if item.get("skipped_model_based"):
                    continue
                key = "loose" if loose else "strict"
                if item.get(key) is not None:
                    vals.append(float(item[key]))
                elif item.get("score") is not None:
                    vals.append(float(item["score"]) if loose else (1.0 if float(item["score"]) >= 0.99 else 0.0))
            elif isinstance(item, (int, float, bool)):
                vals.append(float(item))
        if vals:
            return sum(vals) / len(vals)

    fallback_key = "prompt_loose" if loose else "prompt_strict"
    if fallback_key in row and row[fallback_key] is not None:
        return float(row[fallback_key])
    return None


def load_prompt_scores(
    eval_dir: Union[str, Path],
    metric: str = "instruction_strict",
) -> Dict[str, float]:
    """Load per-prompt scores from ``<eval_dir>/*_details.jsonl`` keyed by ``split::key``."""
    root = Path(eval_dir)
    if not root.is_dir():
        return {}

    scores: Dict[str, float] = {}
    for detail_path in sorted(root.glob("*_details.jsonl")):
        split_name = detail_path.name[: -len("_details.jsonl")]
        for row_idx, row in enumerate(read_jsonl(detail_path)):
            prompt_key = str(row.get("key", row.get("id", row_idx)))
            composite_key = f"{split_name}::{prompt_key}"
            val: Optional[float] = None
            if metric == "prompt_strict":
                if "prompt_strict" in row and row["prompt_strict"] is not None:
                    val = float(row["prompt_strict"])
            elif metric == "prompt_loose":
                if "prompt_loose" in row and row["prompt_loose"] is not None:
                    val = float(row["prompt_loose"])
            elif metric == "instruction_strict":
                val = _extract_instruction_score(row, loose=False)
            elif metric == "instruction_loose":
                val = _extract_instruction_score(row, loose=True)
            else:
                raise ValueError(f"Unsupported metric '{metric}'")

            if val is not None:
                scores[composite_key] = val
    return scores


def compute_pareto_frontier(
    points: Sequence[Mapping[str, Any]],
    quality_key: str = "strict_score",
    cost_key: str = "total_gpu_seconds",
) -> List[Dict[str, Any]]:
    """Identify Pareto-optimal runs (higher quality, lower cost).

    A point ``p`` is dominated iff another point ``q`` has
    ``cost(q) <= cost(p)`` and ``quality(q) >= quality(p)`` with at least one
    strict inequality. Returns copies of non-dominated points sorted by cost.
    """
    valid: List[Tuple[int, float, float, Dict[str, Any]]] = []
    for idx, pt in enumerate(points):
        q_raw = pt.get(quality_key)
        c_raw = pt.get(cost_key)
        if q_raw is None or c_raw is None:
            continue
        q_val = float(q_raw)
        c_val = float(c_raw)
        if math.isnan(q_val) or math.isnan(c_val):
            continue
        valid.append((idx, q_val, c_val, dict(pt)))

    frontier: List[Tuple[float, float, Dict[str, Any]]] = []
    eps = 1e-12
    for i, q_i, c_i, pt_i in valid:
        dominated = False
        for j, q_j, c_j, _ in valid:
            if i == j:
                continue
            if c_j <= c_i + eps and q_j >= q_i - eps:
                if c_j < c_i - eps or q_j > q_i + eps:
                    dominated = True
                    break
        if not dominated:
            frontier.append((c_i, -q_i, pt_i))

    frontier.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in frontier]


def _extract_group_score(bucket: Any, primary_key: str = "instruction_strict_score") -> Optional[float]:
    if bucket is None:
        return None
    if isinstance(bucket, (int, float)):
        return float(bucket)
    if isinstance(bucket, Mapping):
        for candidate in (primary_key, "strict", "instruction_strict_score", "prompt_strict_accuracy"):
            if candidate in bucket and bucket[candidate] is not None:
                return float(bucket[candidate])
    return None


def _derive_breakdowns_from_per_split(
    per_split: Mapping[str, Any],
) -> Dict[str, Dict[str, Optional[float]]]:
    """Backfill resource tiers, transfer splits, and split types from ``per_split`` if missing."""
    tiers: Dict[str, List[float]] = {"high": [], "mid": [], "low": []}
    transfers: Dict[str, List[float]] = {"seen_in_aya": [], "unseen_transfer": []}
    split_types: Dict[str, List[float]] = {"monolingual": [], "cross_lingual": []}

    seen_set = set(SEEN_IN_AYA_LANGUAGES)
    unseen_set = set(UNSEEN_TRANSFER_LANGUAGES)

    for split_name, metrics in (per_split or {}).items():
        score = _extract_group_score(metrics, "instruction_strict_score")
        if score is None:
            continue
        base_lang = split_base_language(str(split_name))
        if is_cross_lingual_split(str(split_name)):
            split_types["cross_lingual"].append(score)
        else:
            split_types["monolingual"].append(score)
            spec = MAXIFE_LANGUAGES.get(base_lang)
            if spec is not None:
                tiers[spec.resource_tier].append(score)
            if base_lang in seen_set:
                transfers["seen_in_aya"].append(score)
            elif base_lang in unseen_set:
                transfers["unseen_transfer"].append(score)

    return {
        "resource_tiers": {k: _mean(v) for k, v in tiers.items()},
        "transfer_splits": {k: _mean(v) for k, v in transfers.items()},
        "split_types": {k: _mean(v) for k, v in split_types.items()},
    }


NO_FEATURE_PREP_METHODS = frozenset(
    {
        "base",
        "baseline",
        "zero_shot",
        "full",
        "full_pool",
        "random",
        "random_quota",
        "random_cap",
        "length_top",
    }
)


def _infer_group_and_seed(
    run_name: str,
    train_metrics: Mapping[str, Any],
    judge_mode: str = "rule_only",
) -> Tuple[str, Optional[int], str, Optional[float], Optional[str]]:
    """Derive canonical multi-seed group key, seed, method, budget, and ablation."""
    method = train_metrics.get("method")
    budget = train_metrics.get("budget_fraction")
    raw_ablation = train_metrics.get("ablation")
    ablation = None if raw_ablation in (None, "", "none") else str(raw_ablation)
    seed = train_metrics.get("seed")

    if seed is None:
        m = SEED_SUFFIX_RE.search(run_name)
        if m:
            seed = int(m.group(1))
    else:
        seed = int(seed)

    base_name = SEED_SUFFIX_RE.sub("", run_name)
    jm_suffix = f"[{judge_mode}]" if judge_mode and judge_mode != "rule_only" else ""
    if method:
        budget_float = float(budget) if budget is not None else None
        if ablation:
            group_key = f"{method}:{ablation}"
        else:
            group_key = str(method)
        if budget_float is not None:
            group_key = f"{group_key}@{budget_float:g}"
        return f"{group_key}{jm_suffix}", seed, str(method), budget_float, ablation

    return f"{base_name}{jm_suffix}", seed, base_name, None, None


def _auto_find_companion_file(eval_dir: Path, filename: str) -> Optional[Path]:
    for candidate in (
        eval_dir / filename,
        eval_dir.parent / filename,
        eval_dir.parent / "preds" / filename,
        eval_dir.parent / "generations" / filename,
    ):
        if candidate.is_file():
            return candidate
    return None


def load_run_result(
    name: str,
    eval_dir: Union[str, Path],
    train_metrics_path: Optional[Union[str, Path]] = None,
    prep_telemetry_path: Optional[Union[str, Path]] = None,
    gen_telemetry_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Load one evaluation run's ``summary.json`` and optional telemetry files.

    Supports both flat ``summary.json`` schemas (``overall``, ``resource_tiers``,
    ``transfer_splits``, ``split_types``, ``categories``, ``per_split``) and
    ``maxife_bridge.py``'s nested schema (``aggregates.*`` and ``splits``).
    """
    eval_path = Path(eval_dir)
    summary_path = eval_path / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing summary.json in {eval_path}")

    with open(summary_path, "r", encoding="utf-8") as fp:
        summary = json.load(fp)

    train_metrics: Dict[str, Any] = {}
    tm_path = Path(train_metrics_path) if train_metrics_path else _auto_find_companion_file(eval_path, "train_metrics.json")
    if tm_path and tm_path.is_file():
        with open(tm_path, "r", encoding="utf-8") as fp:
            train_metrics = json.load(fp)

    prep_telemetry: Dict[str, Any] = {}
    pt_path = Path(prep_telemetry_path) if prep_telemetry_path else _auto_find_companion_file(eval_path, "prep_telemetry.json")
    if pt_path and pt_path.is_file():
        with open(pt_path, "r", encoding="utf-8") as fp:
            prep_telemetry = json.load(fp)

    gen_telemetry: Dict[str, Any] = {}
    gt_path = Path(gen_telemetry_path) if gen_telemetry_path else _auto_find_companion_file(eval_path, "gen_telemetry.json")
    if gt_path and gt_path.is_file():
        with open(gt_path, "r", encoding="utf-8") as fp:
            gen_telemetry = json.load(fp)

    agg_block = summary.get("aggregates") or {}
    overall = summary.get("overall") or agg_block.get("overall") or {}
    per_split = summary.get("per_split") or summary.get("splits") or {}
    categories = summary.get("categories") or agg_block.get("category_macro") or {}
    derived = _derive_breakdowns_from_per_split(per_split)

    raw_tiers = (
        summary.get("resource_tiers")
        or agg_block.get("monolingual_by_resource_tier")
        or agg_block.get("by_resource_tier")
        or {}
    )
    raw_transfers = (
        summary.get("transfer_splits")
        or agg_block.get("monolingual_by_aya_exposure")
        or agg_block.get("by_aya_exposure")
        or {}
    )
    raw_split_types = (
        summary.get("split_types")
        or agg_block.get("by_transfer_mode")
        or {}
    )

    def pick(
        raw_map: Mapping[str, Any],
        derived_map: Mapping[str, Optional[float]],
        *keys: str,
        derived_key: Optional[str] = None,
    ) -> Optional[float]:
        for k in keys:
            val = _extract_group_score(raw_map.get(k))
            if val is not None:
                return val
        return derived_map.get(derived_key or keys[0])

    run_name = name or str(summary.get("run_name") or eval_path.name)
    judge_mode = str(summary.get("judge_mode", "rule_only") or "rule_only")
    group_key, seed, method, budget_fraction, ablation = _infer_group_and_seed(
        run_name, train_metrics, judge_mode=judge_mode
    )

    is_zero_shot_base = (
        not train_metrics
        and any(tok in run_name.lower() for tok in ("base", "zero", "pretrained", "untrained"))
    )

    train_seconds = float(train_metrics.get("wall_clock_seconds", 0.0) or 0.0)
    selection_seconds = float(
        (train_metrics.get("selection_metadata") or {}).get("selection_seconds", 0.0) or 0.0
    )
    prep_wall_seconds = float(prep_telemetry.get("wall_clock_seconds", 0.0) or 0.0)
    if is_zero_shot_base or method in NO_FEATURE_PREP_METHODS:
        # Methods that do not rely on frozen feature extraction incur no feature-prep cost.
        effective_prep_seconds = selection_seconds
    else:
        effective_prep_seconds = prep_wall_seconds + selection_seconds

    total_gpu_seconds = train_seconds + (
        0.0
        if is_zero_shot_base
        else (0.0 if method in NO_FEATURE_PREP_METHODS else prep_wall_seconds)
    )
    peak_vram_mb = max(
        float(train_metrics.get("peak_vram_mb", 0.0) or 0.0),
        float(gen_telemetry.get("peak_vram_mb", 0.0) or 0.0),
    )

    strict_score = _extract_group_score(overall, "instruction_strict_score")
    loose_score = _extract_group_score(overall, "instruction_loose_score")
    prompt_strict = _extract_group_score(overall, "prompt_strict_accuracy")
    prompt_loose = _extract_group_score(overall, "prompt_loose_score")

    return {
        "run_name": run_name,
        "group_key": group_key,
        "method": method,
        "ablation": ablation,
        "budget_fraction": budget_fraction,
        "seed": seed,
        "judge_mode": summary.get("judge_mode", "rule_only"),
        "eval_dir": str(eval_path),
        "strict_score": strict_score,
        "loose_score": loose_score,
        "prompt_strict": prompt_strict,
        "prompt_loose": prompt_loose,
        "high_score": pick(raw_tiers, derived["resource_tiers"], "high"),
        "mid_score": pick(raw_tiers, derived["resource_tiers"], "mid"),
        "low_score": pick(raw_tiers, derived["resource_tiers"], "low"),
        "seen_score": pick(raw_transfers, derived["transfer_splits"], "seen_in_aya"),
        "unseen_score": pick(
            raw_transfers,
            derived["transfer_splits"],
            "unseen_transfer",
            "unseen_zero_shot",
            derived_key="unseen_transfer",
        ),
        "mono_score": pick(raw_split_types, derived["split_types"], "monolingual"),
        "cross_score": pick(raw_split_types, derived["split_types"], "cross_lingual"),
        "training_tokens": int(train_metrics.get("total_prompt_and_response_tokens", 0) or 0),
        "supervised_tokens": int(train_metrics.get("total_supervised_assistant_tokens", 0) or 0),
        "train_seconds": train_seconds,
        "train_gpu_minutes": train_seconds / 60.0,
        "prep_seconds": effective_prep_seconds,
        "total_gpu_seconds": total_gpu_seconds,
        "total_gpu_minutes": total_gpu_seconds / 60.0,
        "peak_vram_mb": peak_vram_mb,
        "gen_seconds": float(gen_telemetry.get("wall_clock_seconds", 0.0) or 0.0),
        "gen_tokens_per_second": gen_telemetry.get("tokens_per_second"),
        "final_train_loss": train_metrics.get("final_train_loss"),
        "final_val_loss": train_metrics.get("final_val_loss"),
        "categories": categories,
        "per_split": per_split,
        "summary": summary,
        "train_metrics": train_metrics,
    }


def discover_runs(
    runs_dir: Union[str, Path],
    prep_telemetry_path: Optional[Union[str, Path]] = None,
    judge_mode: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Auto-discover all subdirectories containing ``summary.json`` under ``runs_dir``."""
    root = Path(runs_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Runs directory does not exist: {root}")
    found: List[Dict[str, Any]] = []
    for summary_file in sorted(root.rglob("summary.json")):
        eval_dir = summary_file.parent
        rel_parts = list(eval_dir.relative_to(root).parts)
        if len(rel_parts) >= 2 and rel_parts[-1] == "eval":
            rel_parts = rel_parts[:-1]
        rel_name = "_".join(rel_parts) if rel_parts else eval_dir.name
        loaded = load_run_result(
            name=rel_name,
            eval_dir=eval_dir,
            prep_telemetry_path=prep_telemetry_path,
        )
        if judge_mode and judge_mode != "all" and loaded.get("judge_mode") != judge_mode:
            continue
        found.append(loaded)
    return found


_AGGREGATED_METRIC_KEYS: Tuple[str, ...] = (
    "strict_score",
    "loose_score",
    "prompt_strict",
    "prompt_loose",
    "high_score",
    "mid_score",
    "low_score",
    "seen_score",
    "unseen_score",
    "mono_score",
    "cross_score",
    "training_tokens",
    "supervised_tokens",
    "train_seconds",
    "train_gpu_minutes",
    "prep_seconds",
    "total_gpu_seconds",
    "total_gpu_minutes",
    "peak_vram_mb",
)


def aggregate_runs(
    runs_spec: Union[Sequence[Mapping[str, Any]], Mapping[str, Union[str, Path]]],
    prep_telemetry_path: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """Aggregate runs across seeds for identical ``(method, budget, ablation)`` configs.

    Accepts either:
    - A sequence of loaded run dicts from ``load_run_result``
    - A sequence of spec dicts ``{"name": ..., "eval_dir": ..., "train_metrics_path": ...}``
    - A mapping ``{run_name: eval_dir}``

    Returns one summary record per config with ``<metric>_mean`` / ``<metric>_std``,
    convenience aliases (e.g. ``strict_score`` = ``strict_score_mean``), and
    ``is_pareto`` flag computed via ``compute_pareto_frontier``.
    """
    loaded: List[Dict[str, Any]] = []
    if isinstance(runs_spec, Mapping):
        for name, eval_dir in runs_spec.items():
            loaded.append(
                load_run_result(
                    name=str(name),
                    eval_dir=eval_dir,
                    prep_telemetry_path=prep_telemetry_path,
                )
            )
    else:
        for item in runs_spec:
            if "strict_score" in item and "group_key" in item:
                loaded.append(dict(item))
            elif "eval_dir" in item:
                loaded.append(
                    load_run_result(
                        name=str(item.get("name", item.get("run_name", ""))),
                        eval_dir=item["eval_dir"],
                        train_metrics_path=item.get("train_metrics_path"),
                        prep_telemetry_path=item.get("prep_telemetry_path", prep_telemetry_path),
                        gen_telemetry_path=item.get("gen_telemetry_path"),
                    )
                )
            else:
                raise ValueError(f"Unrecognized run entry in aggregate_runs: {item}")

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    order: List[str] = []
    for rec in loaded:
        gkey = str(rec["group_key"])
        if gkey not in grouped:
            order.append(gkey)
        grouped[gkey].append(rec)

    aggregated: List[Dict[str, Any]] = []
    for gkey in order:
        members = grouped[gkey]
        first = members[0]
        entry: Dict[str, Any] = {
            "group_key": gkey,
            "method": first.get("method", gkey),
            "ablation": first.get("ablation"),
            "budget_fraction": first.get("budget_fraction"),
            "num_seeds": len(members),
            "seeds": [m.get("seed") for m in members if m.get("seed") is not None],
            "run_names": [m["run_name"] for m in members],
            "eval_dirs": [m["eval_dir"] for m in members if m.get("eval_dir")],
            "judge_mode": first.get("judge_mode", "rule_only"),
        }
        for key in _AGGREGATED_METRIC_KEYS:
            vals = [float(m[key]) for m in members if m.get(key) is not None]
            m_val = _mean(vals)
            s_val = _std(vals) if len(vals) > 1 else 0.0
            entry[f"{key}_mean"] = m_val
            entry[f"{key}_std"] = s_val
            entry[key] = m_val
        aggregated.append(entry)

    pareto_points = compute_pareto_frontier(
        aggregated,
        quality_key="strict_score",
        cost_key="total_gpu_seconds",
    )
    pareto_keys = {pt["group_key"] for pt in pareto_points}
    for entry in aggregated:
        entry["is_pareto"] = entry["group_key"] in pareto_keys

    return aggregated


def _pool_group_prompt_scores(eval_dirs: Sequence[str], metric: str) -> Dict[str, float]:
    """Average per-prompt scores across seeds belonging to the same config group."""
    accum: Dict[str, List[float]] = defaultdict(list)
    for d in eval_dirs:
        per_prompt = load_prompt_scores(d, metric=metric)
        for key, val in per_prompt.items():
            accum[key].append(val)
    return {k: sum(vs) / len(vs) for k, vs in accum.items() if vs}


def run_significance_suite(
    aggregated_runs: Sequence[Mapping[str, Any]],
    baseline_key: Optional[str] = None,
    metric: str = "instruction_strict",
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Run paired bootstrap tests comparing every aggregated config against ``baseline_key``."""
    if not aggregated_runs:
        return {}

    base_entry: Optional[Mapping[str, Any]] = None
    if baseline_key:
        for entry in aggregated_runs:
            if entry["group_key"] == baseline_key or baseline_key in entry.get("run_names", []):
                base_entry = entry
                break
    if base_entry is None:
        for entry in aggregated_runs:
            if any(tok in str(entry["group_key"]).lower() for tok in ("base", "zero")):
                base_entry = entry
                break
    if base_entry is None:
        base_entry = aggregated_runs[0]

    base_scores = _pool_group_prompt_scores(base_entry.get("eval_dirs", []), metric=metric)
    if not base_scores:
        return {}

    results: Dict[str, Dict[str, Any]] = {}
    for entry in aggregated_runs:
        gkey = str(entry["group_key"])
        if gkey == base_entry["group_key"]:
            continue
        cand_scores = _pool_group_prompt_scores(entry.get("eval_dirs", []), metric=metric)
        common = set(base_scores.keys()) & set(cand_scores.keys())
        if not common:
            continue
        test_res = paired_bootstrap_test(
            base_scores,
            cand_scores,
            n_boot=n_boot,
            seed=seed,
        )
        test_res["baseline_key"] = base_entry["group_key"]
        test_res["metric"] = metric
        results[gkey] = test_res
    return results


def _fmt_metric_md(entry: Mapping[str, Any], key: str, digits: int = 3) -> str:
    val = entry.get(f"{key}_mean", entry.get(key))
    if val is None:
        return "-"
    std = float(entry.get(f"{key}_std", 0.0) or 0.0)
    n_seeds = int(entry.get("num_seeds", 1) or 1)
    if n_seeds > 1:
        return f"{float(val):.{digits}f} ± {std:.{digits}f}"
    return f"{float(val):.{digits}f}"


def _fmt_int(val: Optional[float]) -> str:
    if val is None:
        return "-"
    return f"{int(round(float(val))):,}"


def _fmt_budget(budget: Optional[float]) -> str:
    if budget is None:
        return "-"
    return f"{budget * 100:.1f}%"


def generate_markdown_table(
    aggregated_runs: Sequence[Mapping[str, Any]],
    significance_map: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> str:
    """Render a comprehensive Markdown comparison table across quality and cost axes."""
    sig_map = significance_map or {}
    headers = [
        "Method / Config",
        "Budget",
        "Seeds",
        "Strict",
        "Loose",
        "Prompt Strict",
        "High",
        "Mid",
        "Low",
        "Seen (19)",
        "Unseen (4)",
        "Cross-Ling",
        "Train Tokens",
        "GPU Min",
        "Peak VRAM (MB)",
        "Prep (s)",
        "Pareto",
        "Δ vs Base (p)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]
    for entry in aggregated_runs:
        gkey = str(entry["group_key"])
        sig = sig_map.get(gkey)
        if sig:
            star = "**" if sig.get("significant_01") else ("*" if sig.get("significant_05") else "")
            delta_str = f"{sig['mean_diff']:+.3f} (p={sig['p_value']:.3f}){star}"
        else:
            delta_str = "-"

        row = [
            gkey,
            _fmt_budget(entry.get("budget_fraction")),
            str(entry.get("num_seeds", 1)),
            _fmt_metric_md(entry, "strict_score"),
            _fmt_metric_md(entry, "loose_score"),
            _fmt_metric_md(entry, "prompt_strict"),
            _fmt_metric_md(entry, "high_score"),
            _fmt_metric_md(entry, "mid_score"),
            _fmt_metric_md(entry, "low_score"),
            _fmt_metric_md(entry, "seen_score"),
            _fmt_metric_md(entry, "unseen_score"),
            _fmt_metric_md(entry, "cross_score"),
            _fmt_int(entry.get("training_tokens_mean", entry.get("training_tokens"))),
            f"{float(entry.get('train_gpu_minutes_mean', entry.get('train_gpu_minutes', 0.0)) or 0.0):.1f}",
            f"{float(entry.get('peak_vram_mb_mean', entry.get('peak_vram_mb', 0.0)) or 0.0):.0f}",
            f"{float(entry.get('prep_seconds_mean', entry.get('prep_seconds', 0.0)) or 0.0):.1f}",
            "Yes" if entry.get("is_pareto") else "No",
            delta_str,
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _escape_latex(text: str) -> str:
    replacements = (
        ("\\", r"\textbackslash{}"),
        ("_", r"\_"),
        ("%", r"\%"),
        ("&", r"\&"),
        ("#", r"\#"),
    )
    out = str(text)
    for src, dst in replacements:
        out = out.replace(src, dst)
    return out


def generate_latex_table(
    aggregated_runs: Sequence[Mapping[str, Any]],
    significance_map: Optional[Mapping[str, Mapping[str, Any]]] = None,
    caption: str = "Main MaXIFE comparison across budgeted LoRA data selection methods (mean $\\pm$ std across seeds).",
    label: str = "tab:maxife_main",
) -> str:
    """Render a publication-ready ACL LaTeX table with ``booktabs`` and ``\\textbf{}``."""
    sig_map = significance_map or {}
    score_cols = (
        "strict_score",
        "loose_score",
        "prompt_strict",
        "high_score",
        "mid_score",
        "low_score",
        "seen_score",
        "unseen_score",
        "cross_score",
    )

    best_by_col: Dict[str, Optional[float]] = {}
    for col in score_cols:
        vals = [
            float(e.get(f"{col}_mean", e.get(col)))
            for e in aggregated_runs
            if e.get(f"{col}_mean", e.get(col)) is not None
        ]
        best_by_col[col] = max(vals) if vals else None

    def fmt_cell(entry: Mapping[str, Any], col: str, append_sig: bool = False) -> str:
        raw = entry.get(f"{col}_mean", entry.get(col))
        if raw is None:
            return "--"
        val = float(raw)
        std = float(entry.get(f"{col}_std", 0.0) or 0.0)
        n_seeds = int(entry.get("num_seeds", 1) or 1)
        is_best = best_by_col[col] is not None and abs(val - best_by_col[col]) <= 1e-9  # type: ignore[operator]
        num_str = f"{val:.3f}"
        if is_best:
            num_str = f"\\textbf{{{num_str}}}"
        if n_seeds > 1:
            cell = f"{num_str} $\\pm$ {std:.3f}"
        else:
            cell = num_str
        if append_sig:
            sig = sig_map.get(str(entry["group_key"]))
            if sig:
                if sig.get("significant_01"):
                    cell += "$^{\\ddagger}$"
                elif sig.get("significant_05"):
                    cell += "$^{\\dagger}$"
        return cell

    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrrrrrr}",
        "\\toprule",
        "Method & Budget & Strict & Loose & P-Strict & High & Mid & Low & Seen & Unseen & Cross & Tokens & GPU Min \\\\",
        "\\midrule",
    ]
    for entry in aggregated_runs:
        gkey = _escape_latex(str(entry["group_key"]))
        budget = _escape_latex(_fmt_budget(entry.get("budget_fraction")))
        tokens = _fmt_int(entry.get("training_tokens_mean", entry.get("training_tokens")))
        gpu_min = f"{float(entry.get('train_gpu_minutes_mean', entry.get('train_gpu_minutes', 0.0)) or 0.0):.1f}"
        cells = [
            gkey,
            budget,
            fmt_cell(entry, "strict_score", append_sig=True),
            fmt_cell(entry, "loose_score"),
            fmt_cell(entry, "prompt_strict"),
            fmt_cell(entry, "high_score"),
            fmt_cell(entry, "mid_score"),
            fmt_cell(entry, "low_score"),
            fmt_cell(entry, "seen_score"),
            fmt_cell(entry, "unseen_score"),
            fmt_cell(entry, "cross_score"),
            tokens,
            gpu_min,
        ]
        lines.append(" & ".join(cells) + " \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            f"\\caption{{{caption} $^{{\\dagger}}p<0.05$, $^{{\\ddagger}}p<0.01$ via paired bootstrap against baseline.}}",
            f"\\label{{{label}}}",
            "\\end{table*}",
        ]
    )
    return "\n".join(lines)


def _diagnose_baseline(baseline_run: Optional[Mapping[str, Any]]) -> Tuple[List[Tuple[str, float, str]], List[Tuple[str, float, int]]]:
    """Identify weakest languages and weakest constraint categories from baseline run."""
    if not baseline_run:
        return [], []

    per_split = baseline_run.get("per_split") or {}
    lang_rows: List[Tuple[str, float, str]] = []
    unseen_set = set(UNSEEN_TRANSFER_LANGUAGES)
    for split_name, metrics in per_split.items():
        score = _extract_group_score(metrics, "instruction_strict_score")
        if score is None:
            continue
        base_lang = split_base_language(str(split_name))
        spec = MAXIFE_LANGUAGES.get(base_lang)
        tag_parts: List[str] = []
        if is_cross_lingual_split(str(split_name)):
            tag_parts.append("跨语言")
        if spec:
            tag_parts.append(f"{spec.resource_tier}-resource")
        if base_lang in unseen_set:
            tag_parts.append("Aya未见零样本")
        lang_rows.append((str(split_name), float(score), ", ".join(tag_parts) or "unknown"))
    lang_rows.sort(key=lambda item: item[1])

    categories = baseline_run.get("categories") or {}
    cat_rows: List[Tuple[str, float, int]] = []
    for cat_name, metrics in categories.items():
        if isinstance(metrics, Mapping):
            score = _extract_group_score(metrics, "strict")
            count = int(metrics.get("count", 0) or 0)
        elif isinstance(metrics, (int, float)):
            score = float(metrics)
            count = 0
        else:
            score = None
            count = 0
        if score is not None:
            cat_rows.append((str(cat_name), float(score), count))
    cat_rows.sort(key=lambda item: item[1])
    return lang_rows, cat_rows


def generate_professor_report(
    aggregated_runs: Sequence[Mapping[str, Any]],
    raw_runs: Optional[Sequence[Mapping[str, Any]]] = None,
    baseline_name: Optional[str] = None,
    significance_map: Optional[Mapping[str, Mapping[str, Any]]] = None,
    output_path: Optional[Union[str, Path]] = None,
) -> str:
    """Generate a crisp, honest Chinese academic progress report for Prof. Jinglu Hu."""
    sig_map = significance_map or {}
    raw_list = list(raw_runs or [])
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    baseline_agg: Optional[Mapping[str, Any]] = None
    if baseline_name:
        for entry in aggregated_runs:
            if entry["group_key"] == baseline_name or baseline_name in entry.get("run_names", []):
                baseline_agg = entry
                break
    if baseline_agg is None:
        for entry in aggregated_runs:
            if any(tok in str(entry["group_key"]).lower() for tok in ("base", "zero")):
                baseline_agg = entry
                break
    if baseline_agg is None and aggregated_runs:
        baseline_agg = aggregated_runs[0]

    baseline_raw: Optional[Mapping[str, Any]] = None
    if raw_list:
        if baseline_agg is not None:
            for r in raw_list:
                if r.get("group_key") == baseline_agg["group_key"] or r.get("run_name") == baseline_name:
                    baseline_raw = r
                    break
        if baseline_raw is None:
            baseline_raw = raw_list[0]

    weak_langs, weak_cats = _diagnose_baseline(baseline_raw)
    md_table = generate_markdown_table(aggregated_runs, significance_map=sig_map)

    ranked_by_strict = sorted(
        [e for e in aggregated_runs if e.get("strict_score") is not None],
        key=lambda e: float(e["strict_score"]),
        reverse=True,
    )
    best_run = ranked_by_strict[0] if ranked_by_strict else None
    pareto_runs = [e for e in aggregated_runs if e.get("is_pareto")]

    judge_modes = sorted({str(e.get("judge_mode", "rule_only")) for e in aggregated_runs})
    max_seeds = max((int(e.get("num_seeds", 1) or 1) for e in aggregated_runs), default=1)

    lines: List[str] = [
        "# MaXIFE 预算化多语言指令微调（LoRA + QL-Select）阶段实验进展汇报",
        "",
        f"> 生成时间：{timestamp}  |  评测模式：{', '.join(judge_modes) or 'rule_only'}  |  参与统计配置数：{len(aggregated_runs)}",
        "",
        "## 1. 实验设置与防泄漏协议",
        "",
        "- **研究问题**：在统一多语言基座与严格对齐的训练 token 预算下，检验准线性核数据选择（QL-Select：全局线性不确定性 + 局部 RBF 分歧 + 覆盖增益 + 语言/约束配额）能否在 MaXIFE 基准上提升低资源语言与困难约束的跟随表现，并改善质量—训练成本 Pareto 前沿。",
        "- **防泄漏数据协议**：训练候选池严格排除 MaXIFE 评测集文本（NFKC 规范化精确/近似去重），并将 23 种 MaXIFE 目标语言明确划分为 **19 种 Aya 可见语言** 与 **4 种严格零样本未见迁移语言**（Armenian `hy`、Georgian `ka`、Quechua `qu`、Romanian `ro`），确保跨语言泛化结果可独立检验。",
        f"- **统计口径**：汇报总体 Instruction Strict / Loose 与 Prompt Strict 分数，并按 High / Mid / Low 资源层级、Seen / Unseen 迁移划分、单语 / 跨语言拆分展示；显著性检验采用按样本对齐的 Paired Bootstrap（双侧 $p$ 值与 95% CI）。",
        "",
        "## 2. 基线诊断（Baseline Diagnosis）",
        "",
    ]

    if baseline_agg is not None:
        base_strict = baseline_agg.get("strict_score")
        base_loose = baseline_agg.get("loose_score")
        lines.append(
            f"- **基线配置**：`{baseline_agg['group_key']}`，Overall Strict = "
            f"`{base_strict:.3f}`" if base_strict is not None else f"- **基线配置**：`{baseline_agg['group_key']}`"
        )
        if base_strict is not None and base_loose is not None:
            lines[-1] += f"，Overall Loose = `{base_loose:.3f}`。"
        if weak_langs:
            top_weak_langs = weak_langs[:5]
            lang_summary = "、".join(
                f"`{name}` ({score:.3f}, {tag})" for name, score, tag in top_weak_langs
            )
            lines.append(f"- **最薄弱语言（Top-{len(top_weak_langs)}）**：{lang_summary}。")
        else:
            lines.append("- **最薄弱语言**：当前汇总未包含按语言拆分的 `per_split` 明细。")
        if weak_cats:
            top_weak_cats = weak_cats[:5]
            cat_summary = "、".join(
                f"`{cat}` ({score:.3f}, n={cnt})" if cnt else f"`{cat}` ({score:.3f})"
                for cat, score, cnt in top_weak_cats
            )
            lines.append(f"- **最薄弱约束类别（Top-{len(top_weak_cats)}）**：{cat_summary}。")
        else:
            lines.append("- **最薄弱约束类别**：当前汇总未包含按类别拆分的 `categories` 明细。")
    else:
        lines.append("- 暂无可用基线运行结果。")

    lines.extend(
        [
            "",
            "## 3. LoRA 与 QL-Select 主对比结果",
            "",
            md_table,
            "",
            "### 显著性与假设检验（Paired Bootstrap）",
            "",
        ]
    )

    if sig_map:
        for gkey, sig in sig_map.items():
            verdict = (
                "统计显著（$p < 0.01$）"
                if sig.get("significant_01")
                else ("统计显著（$p < 0.05$）" if sig.get("significant_05") else "未达到 $p < 0.05$ 显著阈值")
            )
            lines.append(
                f"- `{gkey}` vs `{sig['baseline_key']}`（{sig['metric']}, $n={sig['n']}$）："
                f"$\\Delta = {sig['mean_diff']:+.4f}$，95% CI $[{sig['ci_low']:+.4f}, {sig['ci_high']:+.4f}]$，"
                f"$p = {sig['p_value']:.4f}$ —— **{verdict}**。"
            )
    else:
        lines.append(
            "- 当前未检测到可对齐的 `*_details.jsonl` 逐样本评分文件（或仅包含单组配置），暂未计算 Paired Bootstrap 显著性；请保留各 run 目录下的 `<split>_details.jsonl` 后重跑分析。"
        )

    lines.extend(
        [
            "",
            "## 4. 质量—成本 Pareto 前沿分析",
            "",
        ]
    )
    if pareto_runs:
        pareto_desc = "、".join(
            f"`{e['group_key']}` (Strict={e['strict_score']:.3f}, 总GPU耗时={e['total_gpu_seconds']/60.0:.1f} min)"
            for e in pareto_runs
            if e.get("strict_score") is not None
        )
        lines.append(f"- **Pareto 最优配置集合**：{pareto_desc}。")
    if best_run is not None and baseline_agg is not None and best_run["group_key"] != baseline_agg["group_key"]:
        delta = (
            float(best_run["strict_score"]) - float(baseline_agg["strict_score"])
            if baseline_agg.get("strict_score") is not None
            else 0.0
        )
        lines.append(
            f"- **最高 Strict 配置**：`{best_run['group_key']}`（Strict = `{best_run['strict_score']:.3f}`，"
            f"相对基线 `{delta:+.3f}`，训练耗时 `{best_run['train_gpu_minutes']:.1f}` min，"
            f"准备耗时 `{best_run['prep_seconds']:.1f}` s，峰值显存 `{best_run['peak_vram_mb']:.0f}` MB）。"
        )

    lines.extend(
        [
            "",
            "## 5. 诚实局限性与下一步计划",
            "",
        ]
    )
    if max_seeds < 3:
        lines.append(
            f"- **随机种子数不足**：当前最大重复种子数为 `{max_seeds}`，尚不足以构成投稿级稳健统计证据；下一步需补齐至少 3 个随机种子（如 42 / 7 / 21）并报告均值与标准差。"
        )
    if "rule_only" in judge_modes and len(judge_modes) == 1:
        lines.append(
            "- **评审范围说明**：本轮结果基于 MaXIFE 的 `rule_only`（7 大类可程序化规则约束），尚未包含 4 大类模型评审约束（`style` / `tone` / `content` / `language_switch`）；后续将开启 `--judge-mode local_judge`（本地开源 7B 评审模型）补全全部 47 个子类别。"
        )
    lines.extend(
        [
            "- **下一步执行清单**：",
            "  1. 在当前 3B 基座上完成 5% / 12.5% / 25% 三档预算的 QL-Select 消融（去掉全局项、去掉局部 RBF 项、去掉配额项）并核查低资源及 4 种未见语言增益。",
            "  2. 将通过 3B 筛选的优胜配置扩展至 23 种全单语 + 跨语言拆分，并在 7B 模型或第二个多语言基座上复验。",
            "  3. 若在严格 token 对齐与 3 种子下 QL-Select 未体现稳定显著优势，将如实收缩主张，转向「多语言指令微调的数据效率与语言/约束覆盖实证分析」。",
            "",
        ]
    )

    report = "\n".join(lines)
    if output_path is not None:
        out = Path(output_path)
        ensure_dir(out.parent)
        out.write_text(report, encoding="utf-8")
    return report


def _parse_run_arg(spec: str) -> Tuple[str, str, Optional[str]]:
    """Parse ``name=eval_dir[:train_metrics.json]``."""
    if "=" not in spec:
        raise ValueError(f"Invalid --run specification '{spec}'; expected name=eval_dir[:train_metrics.json]")
    name, rest = spec.split("=", 1)
    if ":" in rest:
        eval_dir, tm_path = rest.split(":", 1)
    else:
        eval_dir, tm_path = rest, None
    return name.strip(), eval_dir.strip(), (tm_path.strip() if tm_path else None)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze MaXIFE LoRA + QL-Select runs, bootstrap significance, Pareto frontier, and reports."
    )
    parser.add_argument(
        "--runs-dir",
        type=str,
        default=None,
        help="Root directory to auto-discover subdirectories containing summary.json.",
    )
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Explicit run spec 'name=eval_dir[:train_metrics.json]' (repeatable).",
    )
    parser.add_argument(
        "--baseline-name",
        type=str,
        default=None,
        help="Baseline run/group name for diagnosis and paired bootstrap testing.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write comparison_table.md, acl_table.tex, professor_report.md, analysis_summary.json.",
    )
    parser.add_argument(
        "--prep-telemetry",
        type=str,
        default=None,
        help="Optional path to shared prep_telemetry.json for feature extraction cost attribution.",
    )
    parser.add_argument(
        "--judge-mode",
        type=str,
        choices=["all", "rule_only", "local_judge", "openai_api"],
        default="all",
        help="Optional judge_mode filter when auto-discovering runs under --runs-dir.",
    )
    parser.add_argument(
        "--sig-metric",
        type=str,
        choices=["instruction_strict", "instruction_loose", "prompt_strict", "prompt_loose"],
        default="instruction_strict",
        help="Per-prompt score metric used for paired bootstrap significance testing.",
    )
    parser.add_argument("--n-boot", type=int, default=2000, help="Number of bootstrap resamples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for bootstrap resampling.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    raw_runs: List[Dict[str, Any]] = []
    if args.runs_dir:
        raw_runs.extend(
            discover_runs(
                args.runs_dir,
                prep_telemetry_path=args.prep_telemetry,
                judge_mode=args.judge_mode,
            )
        )
    for spec in args.run:
        name, eval_dir, tm_path = _parse_run_arg(spec)
        raw_runs.append(
            load_run_result(
                name=name,
                eval_dir=eval_dir,
                train_metrics_path=tm_path,
                prep_telemetry_path=args.prep_telemetry,
            )
        )

    if not raw_runs:
        raise ValueError("No runs found. Pass --runs-dir or at least one --run name=eval_dir.")

    aggregated = aggregate_runs(raw_runs, prep_telemetry_path=args.prep_telemetry)
    sig_map = run_significance_suite(
        aggregated,
        baseline_key=args.baseline_name,
        metric=args.sig_metric,
        n_boot=args.n_boot,
        seed=args.seed,
    )

    out_dir = ensure_dir(args.output_dir)
    md_table = generate_markdown_table(aggregated, significance_map=sig_map)
    latex_table = generate_latex_table(aggregated, significance_map=sig_map)
    report_path = out_dir / "professor_report.md"
    report_md = generate_professor_report(
        aggregated_runs=aggregated,
        raw_runs=raw_runs,
        baseline_name=args.baseline_name,
        significance_map=sig_map,
        output_path=report_path,
    )

    (out_dir / "comparison_table.md").write_text(md_table + "\n", encoding="utf-8")
    (out_dir / "acl_table.tex").write_text(latex_table + "\n", encoding="utf-8")

    summary_payload = {
        "aggregated_runs": aggregated,
        "significance": sig_map,
        "pareto_frontier": [r["group_key"] for r in aggregated if r.get("is_pareto")],
    }
    with open(out_dir / "analysis_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary_payload, fp, ensure_ascii=False, indent=2)

    print(md_table)
    print(f"\nSaved analysis artifacts to {out_dir} (report: {report_path}, {len(report_md)} chars).")


if __name__ == "__main__":
    main()
