"""Bridge wrapping official OPPO-Mente-Lab/MaXIFE without mutating third_party/MaXIFE.

Supports three evaluation modes:
  - ``rule_only`` (default): evaluates all 32 deterministic rule-based subcategories
    using MaXIFE's exact ``InstructionEvaluator`` classes while cleanly marking the
    15 model-based subcategories (``style:``, ``tone:``, ``content:``,
    ``language_switch:``) as ``skipped_model_based=True`` (not 0.0).
  - ``local_judge``: evaluates model-based constraints in batches using a local
    Hugging Face (``transformers``) or ``vllm`` open-source judge model with
    MaXIFE's exact ``PROMPT_TEMPLATES`` and official system prompt (0 / 0.7 / 1).
  - ``openai_api``: evaluates model-based constraints via the modern ``openai>=1.0``
    Python SDK reading API keys strictly from environment variables.

Keep all top-level imports pure Python stdlib + ``maxife_lab.config`` so this
module imports and runs rule-only evaluation cleanly on minimal local machines.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import math
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from maxife_lab.config import (
    ALL_11_CATEGORIES,
    ALL_CROSS_LINGUAL_SPLITS,
    MAXIFE_LANGUAGES,
    MODEL_PREFIXES,
    ProgressReporter,
    append_jsonl,
    detect_gpu_profile,
    ensure_dir,
    is_cross_lingual_split,
    read_jsonl,
    resolve_language_list,
    split_base_language,
    write_jsonl,
)

logger = logging.getLogger(__name__)

MAXIFE_REPO_URL = "https://github.com/OPPO-Mente-Lab/MaXIFE.git"
STRICT_THRESHOLD = 0.99
VALID_JUDGE_MODES = ("rule_only", "local_judge", "openai_api")
VALID_JUDGE_BACKENDS = ("hf", "vllm")
VALID_JUDGE_SCORES = (0.0, 0.7, 1.0)

# Exact official system prompt from OPPO-Mente-Lab/MaXIFE/model_based_evaluation.py
OFFICIAL_JUDGE_SYSTEM_PROMPT = (
    "You are a professional language evaluation assistant, skilled at determining "
    "whether text meets specific language requirements. Please only respond with "
    "one of three scores: 0, 0.7, or 1. Your response should be a single number "
    "without any additional text or explanations."
)


@dataclass(frozen=True)
class MaXIFEModules:
    """Cached dynamically loaded official MaXIFE components."""

    repo_dir: Path
    instructions_module: Any
    evaluator_module: Any
    prompt_template_module: Any
    instruction_classes: Dict[str, type]
    prompt_templates: Dict[str, str]


_LOADED_MODULES_CACHE: Dict[Path, MaXIFEModules] = {}


def is_model_based_instruction(instruction_id: str) -> bool:
    """Return True if the instruction ID belongs to one of MaXIFE's 4 model-judged categories."""
    return str(instruction_id).startswith(MODEL_PREFIXES)


def instruction_category(instruction_id: str) -> str:
    """Extract the top-level MaXIFE category prefix (e.g., ``keywords:frequency`` -> ``keywords``)."""
    text = str(instruction_id)
    return text.split(":", 1)[0] if ":" in text else text


def get_split_input_path(maxife_dir: str | Path, split_name: str) -> Path:
    """Return the official MaXIFE input JSONL path for a given split name."""
    return Path(maxife_dir) / "data" / "input" / f"{split_name}.jsonl"


def _expand_language_args(languages: Sequence[str]) -> List[str]:
    """Support both space-separated and comma-separated language/preset CLI arguments."""
    expanded: List[str] = []
    for item in languages:
        for token in str(item).split(","):
            tok = token.strip()
            if tok:
                expanded.append(tok)
    return resolve_language_list(expanded)


def ensure_maxife_repo(
    maxife_dir: str | Path,
    auto_clone: bool = False,
    *,
    repo_url: str = MAXIFE_REPO_URL,
) -> Path:
    """Verify ``maxife_dir`` contains official MaXIFE files, optionally cloning it.

    Checks for ``instructions.py`` and ``data/input``. When missing:
      - If ``auto_clone=True``, clones ``OPPO-Mente-Lab/MaXIFE`` with
        ``git clone --depth 1``.
      - Otherwise raises a clear ``FileNotFoundError``.
    """
    target = Path(maxife_dir)
    instructions_file = target / "instructions.py"
    input_dir = target / "data" / "input"

    if instructions_file.is_file() and input_dir.is_dir():
        return target.resolve()

    if not auto_clone:
        missing = []
        if not instructions_file.is_file():
            missing.append("instructions.py")
        if not input_dir.is_dir():
            missing.append("data/input/")
        raise FileNotFoundError(
            f"Official MaXIFE repository not found at '{target}' "
            f"(missing: {', '.join(missing)}). "
            f"Pass auto_clone=True or run: git clone --depth 1 {repo_url} {target}"
        )

    if target.exists() and any(target.iterdir()):
        raise FileExistsError(
            f"Cannot auto-clone MaXIFE into non-empty directory '{target}' "
            f"that lacks instructions.py or data/input."
        )

    ensure_dir(target.parent)
    if target.exists() and not any(target.iterdir()):
        target.rmdir()

    logger.info("Cloning official MaXIFE repository into %s ...", target)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(target)],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Failed to clone MaXIFE from {repo_url} into '{target}': {exc.stderr.strip()}"
        ) from exc

    if not (instructions_file.is_file() and input_dir.is_dir()):
        raise FileNotFoundError(
            f"Cloned repository at '{target}' is still missing instructions.py or data/input."
        )
    return target.resolve()


def _exec_module_from_path(module_name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_maxife_modules(
    maxife_dir: str | Path,
    *,
    auto_clone: bool = False,
) -> MaXIFEModules:
    """Dynamically load and cache MaXIFE's official evaluator modules without mutating them."""
    repo_dir = ensure_maxife_repo(maxife_dir, auto_clone=auto_clone)
    cached = _LOADED_MODULES_CACHE.get(repo_dir)
    if cached is not None:
        return cached

    instructions_path = repo_dir / "instructions.py"
    evaluator_path = repo_dir / "instruction_evaluator.py"
    prompt_template_path = repo_dir / "prompt_template.py"

    for required in (instructions_path, evaluator_path, prompt_template_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing required official MaXIFE file: {required}")

    prev_dont_write_bytecode = sys.dont_write_bytecode
    prev_instructions_mod = sys.modules.get("instructions")
    cache_tag = abs(hash(str(repo_dir)))

    try:
        # Avoid writing .pyc files inside third_party/MaXIFE
        sys.dont_write_bytecode = True

        instructions_mod = _exec_module_from_path(
            f"_maxife_instructions_{cache_tag}", instructions_path
        )
        prompt_template_mod = _exec_module_from_path(
            f"_maxife_prompt_template_{cache_tag}", prompt_template_path
        )

        # Temporarily expose MaXIFE's instructions module so instruction_evaluator.py's
        # `from instructions import *` resolves cleanly without polluting global imports.
        sys.modules["instructions"] = instructions_mod
        evaluator_mod = _exec_module_from_path(
            f"_maxife_instruction_evaluator_{cache_tag}", evaluator_path
        )
    finally:
        sys.dont_write_bytecode = prev_dont_write_bytecode
        if prev_instructions_mod is None:
            sys.modules.pop("instructions", None)
        else:
            sys.modules["instructions"] = prev_instructions_mod

    official_eval = evaluator_mod.InstructionEvaluator()
    instruction_classes = dict(official_eval.instruction_classes)
    prompt_templates = dict(prompt_template_mod.PROMPT_TEMPLATES)

    bundle = MaXIFEModules(
        repo_dir=repo_dir,
        instructions_module=instructions_mod,
        evaluator_module=evaluator_mod,
        prompt_template_module=prompt_template_mod,
        instruction_classes=instruction_classes,
        prompt_templates=prompt_templates,
    )
    _LOADED_MODULES_CACHE[repo_dir] = bundle
    return bundle


def _match_canonical_judge_score(value: float) -> Optional[float]:
    for target in VALID_JUDGE_SCORES:
        if math.isclose(value, target, abs_tol=1e-6):
            return target
    return None


_EXPLICIT_SCORE_RE = re.compile(
    r"(?:score|rating|grade|result|answer)\s*(?:is|:|=)\s*[\*_`'\"\(\[]*"
    r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))",
    re.IGNORECASE,
)
_STANDALONE_NUM_RE = re.compile(r"(?<!\w)([+-]?(?:\d+(?:\.\d+)?|\.\d+))(?!\w)")
_OUT_OF_ONE_RE = re.compile(r"(?:/\s*1(?:\.0+)?|out\s+of\s+1(?:\.0+)?)", re.IGNORECASE)


def parse_judge_score_with_status(text: Any) -> Tuple[float, bool]:
    """Parse a judge output into ``(score, is_valid)`` where valid scores are 0.0, 0.7, or 1.0."""
    if text is None or isinstance(text, bool):
        return 0.0, False

    if isinstance(text, (int, float)):
        matched = _match_canonical_judge_score(float(text))
        return (matched, True) if matched is not None else (0.0, False)

    raw = str(text).strip()
    if not raw:
        return 0.0, False

    # 1. Direct numeric response (allowing lightweight markdown wrappers / trailing punctuation)
    cleaned = raw.strip(" \t\r\n*_`'\"()[]")
    if cleaned.endswith((".", ",", "!", ";")) and not re.fullmatch(r"\.\d+", cleaned):
        cleaned = cleaned[:-1].strip()
    try:
        direct_val = float(cleaned)
        matched = _match_canonical_judge_score(direct_val)
        return (matched, True) if matched is not None else (0.0, False)
    except ValueError:
        pass

    # 2. Explicit score label such as "Score: 0.7" or "Final score is 1.0"
    explicit_matches = _EXPLICIT_SCORE_RE.findall(raw)
    if explicit_matches:
        try:
            val = float(explicit_matches[-1])
        except ValueError:
            return 0.0, False
        matched = _match_canonical_judge_score(val)
        return (matched, True) if matched is not None else (0.0, False)

    # 3. Standalone final line containing only the numeric score
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) > 1:
        tail = lines[-1].strip(" \t*_`'\"()[]")
        if tail.endswith((".", ",", "!", ";")) and not re.fullmatch(r"\.\d+", tail):
            tail = tail[:-1].strip()
        try:
            tail_val = float(tail)
            matched = _match_canonical_judge_score(tail_val)
            if matched is not None:
                return matched, True
        except ValueError:
            pass

    # 4. Standalone numeric tokens in free text
    tokens = _STANDALONE_NUM_RE.findall(raw)
    if len(tokens) == 1:
        try:
            val = float(tokens[0])
        except ValueError:
            return 0.0, False
        matched = _match_canonical_judge_score(val)
        return (matched, True) if matched is not None else (0.0, False)

    if len(tokens) == 2 and _OUT_OF_ONE_RE.search(raw):
        try:
            val = float(tokens[0])
        except ValueError:
            return 0.0, False
        matched = _match_canonical_judge_score(val)
        return (matched, True) if matched is not None else (0.0, False)

    return 0.0, False


def parse_judge_score(text: Any) -> float:
    """Extract a valid MaXIFE judge score (0.0, 0.7, or 1.0) with safe fallback to 0.0."""
    score, _ = parse_judge_score_with_status(text)
    return score


def _percentile(sorted_values: Sequence[float], pct: float) -> float:
    """Pure-Python linear-interpolation percentile matching numpy.percentile."""
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_values[0])
    pos = (pct / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac)


def _summarize_boot_samples(samples: List[float], n_boot: int) -> Dict[str, Any]:
    if not samples:
        return {"low": 0.0, "high": 0.0, "mean": 0.0, "std": 0.0, "n_boot": 0}
    samples.sort()
    mean_v = sum(samples) / len(samples)
    var_v = sum((x - mean_v) ** 2 for x in samples) / len(samples)
    return {
        "low": round(_percentile(samples, 2.5), 6),
        "high": round(_percentile(samples, 97.5), 6),
        "mean": round(mean_v, 6),
        "std": round(math.sqrt(var_v), 6),
        "n_boot": n_boot,
    }


def compute_prompt_cluster_bootstrap_ci(
    evaluated_prompt_records: Sequence[Dict[str, Any]],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Compute 95% cluster-bootstrap CIs resampling prompts with replacement.

    Resampling at the prompt level respects within-prompt correlation across
    multiple constraints attached to the same prompt.
    """
    n_prompts = len(evaluated_prompt_records)
    if n_prompts == 0 or n_boot <= 0:
        empty = {"low": 0.0, "high": 0.0, "mean": 0.0, "std": 0.0, "n_boot": 0}
        return {
            "instruction_strict_score": dict(empty),
            "instruction_loose_score": dict(empty),
            "prompt_strict_accuracy": dict(empty),
            "prompt_loose_score": dict(empty),
        }

    # Pre-extract per-prompt aggregates into compact parallel tuples for speed.
    p_eval: List[int] = []
    p_score_sum: List[float] = []
    p_strict_hits: List[int] = []
    p_strict: List[float] = []
    p_loose: List[float] = []

    for rec in evaluated_prompt_records:
        scores = [
            float(item["score"])
            for item in rec["instruction_scores"]
            if not item.get("skipped_model_based", False) and item.get("score") is not None
        ]
        if not scores:
            continue
        cnt = len(scores)
        s_sum = sum(scores)
        s_hits = sum(1 for s in scores if s >= STRICT_THRESHOLD)
        p_eval.append(cnt)
        p_score_sum.append(s_sum)
        p_strict_hits.append(s_hits)
        p_strict.append(1.0 if s_hits == cnt else 0.0)
        p_loose.append(s_sum / cnt)

    m = len(p_eval)
    if m == 0:
        empty = {"low": 0.0, "high": 0.0, "mean": 0.0, "std": 0.0, "n_boot": 0}
        return {
            "instruction_strict_score": dict(empty),
            "instruction_loose_score": dict(empty),
            "prompt_strict_accuracy": dict(empty),
            "prompt_loose_score": dict(empty),
        }

    rng = random.Random(seed)
    indices = range(m)
    inst_strict_dist: List[float] = []
    inst_loose_dist: List[float] = []
    prompt_strict_dist: List[float] = []
    prompt_loose_dist: List[float] = []

    for _ in range(n_boot):
        sample = rng.choices(indices, k=m)
        tot_eval = 0
        tot_score = 0.0
        tot_strict_hits = 0
        tot_p_strict = 0.0
        tot_p_loose = 0.0
        for idx in sample:
            tot_eval += p_eval[idx]
            tot_score += p_score_sum[idx]
            tot_strict_hits += p_strict_hits[idx]
            tot_p_strict += p_strict[idx]
            tot_p_loose += p_loose[idx]
        inst_strict_dist.append(tot_strict_hits / tot_eval if tot_eval > 0 else 0.0)
        inst_loose_dist.append(tot_score / tot_eval if tot_eval > 0 else 0.0)
        prompt_strict_dist.append(tot_p_strict / m)
        prompt_loose_dist.append(tot_p_loose / m)

    return {
        "instruction_strict_score": _summarize_boot_samples(inst_strict_dist, n_boot),
        "instruction_loose_score": _summarize_boot_samples(inst_loose_dist, n_boot),
        "prompt_strict_accuracy": _summarize_boot_samples(prompt_strict_dist, n_boot),
        "prompt_loose_score": _summarize_boot_samples(prompt_loose_dist, n_boot),
    }


def _macro_average_splits(
    split_summaries: Dict[str, Dict[str, Any]],
    selected_splits: Sequence[str],
) -> Dict[str, Any]:
    """Compute macro-averaged metrics across a subset of evaluated splits."""
    valid = [s for s in selected_splits if s in split_summaries]
    if not valid:
        return {
            "num_splits": 0,
            "splits": [],
            "instruction_strict_score": None,
            "instruction_loose_score": None,
            "prompt_strict_accuracy": None,
            "prompt_loose_score": None,
        }

    def _avg(metric: str) -> float:
        vals = [float(split_summaries[s][metric]) for s in valid]
        return round(sum(vals) / len(vals), 6)

    return {
        "num_splits": len(valid),
        "splits": list(valid),
        "instruction_strict_score": _avg("instruction_strict_score"),
        "instruction_loose_score": _avg("instruction_loose_score"),
        "prompt_strict_accuracy": _avg("prompt_strict_accuracy"),
        "prompt_loose_score": _avg("prompt_loose_score"),
    }


def _progress_rows(
    rows: Sequence[Dict[str, Any]], desc: str, unit: str = "prompts"
) -> Iterable[Dict[str, Any]]:
    """Advance after scoring each row, throttling fast rule checks."""
    with ProgressReporter(len(rows), desc, unit) as progress:
        for row in rows:
            yield row
            progress.update()


def _local_judge_batches(
    tasks: Sequence[Dict[str, str]], batch_size: int
) -> Iterable[Sequence[Dict[str, str]]]:
    with ProgressReporter(len(tasks), "[local_judge]", "constraints") as progress:
        for start in range(0, len(tasks), batch_size):
            batch = tasks[start : start + batch_size]
            yield batch
            progress.update(len(batch), refresh=True)


class MaXIFEEvaluator:
    """Official MaXIFE evaluator wrapper with rule-only, local-judge, and OpenAI v1+ modes."""

    def __init__(
        self,
        maxife_dir: str | Path,
        *,
        judge_mode: str = "rule_only",
        judge_model: Optional[str] = None,
        judge_backend: str = "hf",
        judge_batch_size: int = 8,
        judge_max_new_tokens: int = 16,
        judge_dtype: str = "auto",
        judge_use_4bit: bool = False,
        api_base_url: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        api_timeout: float = 60.0,
        api_max_retries: int = 3,
        auto_clone: bool = False,
        seed: int = 42,
        n_boot: int = 1000,
        judge_batch_fn: Optional[Callable[[Sequence[Dict[str, str]]], List[str]]] = None,
    ) -> None:
        if judge_mode not in VALID_JUDGE_MODES:
            raise ValueError(
                f"Invalid judge_mode '{judge_mode}'. Expected one of {VALID_JUDGE_MODES}."
            )
        if judge_backend not in VALID_JUDGE_BACKENDS:
            raise ValueError(
                f"Invalid judge_backend '{judge_backend}'. Expected one of {VALID_JUDGE_BACKENDS}."
            )

        self.maxife_dir = ensure_maxife_repo(maxife_dir, auto_clone=auto_clone)
        self._modules = load_maxife_modules(self.maxife_dir, auto_clone=False)
        self.judge_mode = judge_mode
        self.judge_model = judge_model or (
            "Qwen/Qwen2.5-7B-Instruct" if judge_mode == "local_judge" else "gpt-4o"
        )
        self.judge_backend = judge_backend
        self.judge_batch_size = max(1, int(judge_batch_size))
        self.judge_max_new_tokens = max(1, int(judge_max_new_tokens))
        self.judge_dtype = judge_dtype
        self.judge_use_4bit = bool(judge_use_4bit)
        self.api_base_url = api_base_url
        self.api_key_env = api_key_env
        self.api_timeout = float(api_timeout)
        self.api_max_retries = max(1, int(api_max_retries))
        self.seed = int(seed)
        self.n_boot = int(n_boot)

        # Optional callable hook for testing custom judges without GPU/network.
        self._custom_judge_batch_fn = judge_batch_fn

        # Lazily initialized judge runtimes.
        self._hf_judge_tokenizer: Any = None
        self._hf_judge_model: Any = None
        self._vllm_judge_llm: Any = None
        self._vllm_judge_tokenizer: Any = None
        self._openai_client: Any = None

    @property
    def instruction_classes(self) -> Dict[str, type]:
        return self._modules.instruction_classes

    @property
    def prompt_templates(self) -> Dict[str, str]:
        return self._modules.prompt_templates

    def _build_model_judge_prompt(
        self,
        instruction_id: str,
        kwargs: Dict[str, Any],
        response: str,
        language: str,
    ) -> Tuple[str, str]:
        """Construct MaXIFE's exact (system_prompt, user_prompt) pair for a model-based constraint."""
        cls = self.instruction_classes.get(instruction_id)
        if cls is None:
            raise KeyError(f"Unknown MaXIFE instruction: {instruction_id}")
        instance = cls(language)
        instruction_text = instance.build_description(**(kwargs or {}))
        cls_name = instance.__class__.__name__
        template = self.prompt_templates.get(cls_name)
        if template is None:
            raise KeyError(f"No PROMPT_TEMPLATES entry for instruction class '{cls_name}'")
        user_prompt = template.format(instruction=instruction_text, response=response)
        return OFFICIAL_JUDGE_SYSTEM_PROMPT, user_prompt

    def _evaluate_rule_constraint(
        self,
        instruction_id: str,
        kwargs: Dict[str, Any],
        response: str,
        language: str,
    ) -> Tuple[float, Optional[str]]:
        """Defensively evaluate a single rule-based constraint using official MaXIFE."""
        cls = self.instruction_classes.get(instruction_id)
        if cls is None:
            msg = f"Unknown instruction: {instruction_id}"
            logger.warning(msg)
            return 0.0, msg
        try:
            instance = cls(language)
            instance.build_description(**(kwargs or {}))
            raw_score = instance.check_following(response)
            score = max(0.0, min(1.0, float(raw_score)))
            return score, None
        except Exception as exc:  # noqa: BLE001 - defensive per-constraint isolation
            msg = f"{type(exc).__name__}: {exc}"
            logger.warning("Evaluator error on %s (%s): %s", instruction_id, language, msg)
            return 0.0, msg

    # ------------------------------------------------------------------
    # Model-based judge backends (lazy-imported so stdlib-only mode works)
    # ------------------------------------------------------------------
    def _ensure_hf_judge(self) -> Tuple[Any, Any]:
        if self._hf_judge_model is not None and self._hf_judge_tokenizer is not None:
            return self._hf_judge_tokenizer, self._hf_judge_model

        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        profile = detect_gpu_profile()
        dtype_name = profile["recommended_dtype"] if self.judge_dtype == "auto" else self.judge_dtype
        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype_name, torch.float32)

        tokenizer = AutoTokenizer.from_pretrained(self.judge_model, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        load_kwargs: Dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "device_map": "auto" if torch.cuda.is_available() else None,
        }
        if self.judge_use_4bit:
            from transformers import BitsAndBytesConfig  # type: ignore

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch_dtype,
            )

        model = AutoModelForCausalLM.from_pretrained(self.judge_model, **load_kwargs)
        model.eval()
        if hasattr(model, "generation_config") and model.generation_config is not None:
            model.generation_config.temperature = None
            model.generation_config.top_p = None
            model.generation_config.top_k = None
        self._hf_judge_tokenizer = tokenizer
        self._hf_judge_model = model
        return tokenizer, model

    def _run_hf_judge_batch(self, tasks: Sequence[Dict[str, str]]) -> List[str]:
        import torch  # type: ignore

        tokenizer, model = self._ensure_hf_judge()
        outputs_all: List[str] = []

        for batch in _local_judge_batches(tasks, self.judge_batch_size):
            formatted = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": item["system_prompt"]},
                        {"role": "user", "content": item["user_prompt"]},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for item in batch
            ]
            encoded = tokenizer(formatted, return_tensors="pt", padding=True)
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            prompt_len = encoded["input_ids"].shape[1]

            with torch.inference_mode():
                generated = model.generate(
                    **encoded,
                    max_new_tokens=self.judge_max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            new_tokens = generated[:, prompt_len:]
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            outputs_all.extend(text.strip() for text in decoded)

        return outputs_all

    def _ensure_vllm_judge(self) -> Tuple[Any, Any]:
        if self._vllm_judge_llm is not None and self._vllm_judge_tokenizer is not None:
            return self._vllm_judge_tokenizer, self._vllm_judge_llm

        from transformers import AutoTokenizer  # type: ignore
        from vllm import LLM  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(self.judge_model, trust_remote_code=False)
        vllm_kwargs: Dict[str, Any] = {"model": self.judge_model}
        if self.judge_dtype != "auto":
            vllm_kwargs["dtype"] = self.judge_dtype
        llm = LLM(**vllm_kwargs)
        self._vllm_judge_tokenizer = tokenizer
        self._vllm_judge_llm = llm
        return tokenizer, llm

    def _run_vllm_judge_batch(self, tasks: Sequence[Dict[str, str]]) -> List[str]:
        from vllm import SamplingParams  # type: ignore

        tokenizer, llm = self._ensure_vllm_judge()
        sampling_params = SamplingParams(
            temperature=0.0,
            max_tokens=self.judge_max_new_tokens,
        )
        outputs: List[str] = []
        for batch in _local_judge_batches(tasks, 128):
            prompts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": item["system_prompt"]},
                        {"role": "user", "content": item["user_prompt"]},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for item in batch
            ]
            results = llm.generate(prompts, sampling_params, use_tqdm=False)
            outputs.extend(res.outputs[0].text.strip() if res.outputs else "" for res in results)
        return outputs

    def _ensure_openai_client(self) -> Any:
        if self._openai_client is not None:
            return self._openai_client

        api_key = os.environ.get(self.api_key_env, "").strip()
        if not api_key:
            raise EnvironmentError(
                f"Environment variable '{self.api_key_env}' is not set. "
                f"Set it before running judge_mode='openai_api'."
            )
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "The modern 'openai>=1.0' package is required for judge_mode='openai_api'. "
                "Install it with: pip install 'openai>=1.0'"
            ) from exc

        client_kwargs: Dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.api_timeout,
        }
        if self.api_base_url:
            client_kwargs["base_url"] = self.api_base_url
        self._openai_client = OpenAI(**client_kwargs)
        return self._openai_client

    def _run_openai_judge_batch(self, tasks: Sequence[Dict[str, str]]) -> List[Tuple[str, Optional[str]]]:
        client = self._ensure_openai_client()
        outputs: List[Tuple[str, Optional[str]]] = []

        for item in _progress_rows(tasks, "[openai_api]", "constraints"):
            last_err: Optional[str] = None
            raw_text = ""
            for attempt in range(self.api_max_retries):
                try:
                    resp = client.chat.completions.create(
                        model=self.judge_model,
                        messages=[
                            {"role": "system", "content": item["system_prompt"]},
                            {"role": "user", "content": item["user_prompt"]},
                        ],
                        temperature=0.0,
                        max_tokens=self.judge_max_new_tokens,
                    )
                    content = resp.choices[0].message.content if resp.choices else ""
                    raw_text = (content or "").strip()
                    last_err = None
                    break
                except Exception as exc:  # noqa: BLE001
                    last_err = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "OpenAI judge attempt %d/%d failed: %s",
                        attempt + 1,
                        self.api_max_retries,
                        last_err,
                    )
                    if attempt < self.api_max_retries - 1:
                        time.sleep(min(2.0 ** attempt, 8.0))
            outputs.append((raw_text, last_err))

        return outputs

    def _dispatch_model_judge_tasks(
        self, tasks: Sequence[Dict[str, str]]
    ) -> List[Tuple[str, Optional[str]]]:
        if not tasks:
            return []
        if self._custom_judge_batch_fn is not None:
            raw_texts = self._custom_judge_batch_fn(tasks)
            if len(raw_texts) != len(tasks):
                raise ValueError(
                    f"Custom judge returned {len(raw_texts)} outputs for {len(tasks)} tasks."
                )
            return [(str(t), None) for t in raw_texts]

        if self.judge_mode == "local_judge":
            if self.judge_backend == "vllm":
                texts = self._run_vllm_judge_batch(tasks)
            else:
                texts = self._run_hf_judge_batch(tasks)
            return [(t, None) for t in texts]

        if self.judge_mode == "openai_api":
            return self._run_openai_judge_batch(tasks)

        raise RuntimeError(f"Unexpected judge_mode '{self.judge_mode}' for model judge dispatch")

    # ------------------------------------------------------------------
    # Row / Split / Directory evaluation
    # ------------------------------------------------------------------
    def evaluate_row(self, row: Dict[str, Any], *, split_name: str = "custom") -> Dict[str, Any]:
        """Evaluate a single MaXIFE response row and return its detailed prompt record."""
        details, _ = self._evaluate_rows_internal([row], split_name=split_name)
        return details[0]

    def _evaluate_rows_internal(
        self,
        rows: Sequence[Dict[str, Any]],
        *,
        split_name: str,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        base_lang = split_base_language(split_name)
        cross_lingual = is_cross_lingual_split(split_name)
        default_lang_code = (
            MAXIFE_LANGUAGES[base_lang].maxife_code if base_lang in MAXIFE_LANGUAGES else "en"
        )

        prompt_entries: List[Dict[str, Any]] = []
        pending_judge_jobs: List[Dict[str, Any]] = []
        counters = {
            "num_evaluator_errors": 0,
            "num_judge_parse_warnings": 0,
        }

        scored_rows = _progress_rows(rows, f"[{split_name}] rules") if len(rows) > 1 else rows
        for row_idx, row in enumerate(scored_rows):
            key = row.get("key", row_idx)
            language = str(row.get("language") or default_lang_code)
            raw_response = row.get("response")
            response = "" if raw_response is None else str(raw_response)

            instruction_ids = list(row.get("instruction_id") or [])
            kwargs_list = list(row.get("kwargs") or [])
            if len(kwargs_list) < len(instruction_ids):
                kwargs_list.extend({} for _ in range(len(instruction_ids) - len(kwargs_list)))

            inst_records: List[Dict[str, Any]] = []
            for c_idx, (iid, kw) in enumerate(zip(instruction_ids, kwargs_list)):
                kw_dict = kw if isinstance(kw, dict) else {}
                cat = instruction_category(iid)
                if is_model_based_instruction(iid):
                    if self.judge_mode == "rule_only":
                        inst_records.append(
                            {
                                "instruction_id": iid,
                                "category": cat,
                                "score": None,
                                "loose": None,
                                "strict": None,
                                "skipped_model_based": True,
                                "error": None,
                            }
                        )
                    else:
                        try:
                            sys_p, user_p = self._build_model_judge_prompt(
                                iid, kw_dict, response, language
                            )
                            placeholder = {
                                "instruction_id": iid,
                                "category": cat,
                                "score": 0.0,
                                "loose": 0.0,
                                "strict": False,
                                "skipped_model_based": False,
                                "error": None,
                            }
                            inst_records.append(placeholder)
                            pending_judge_jobs.append(
                                {
                                    "row_idx": row_idx,
                                    "constraint_idx": c_idx,
                                    "instruction_id": iid,
                                    "system_prompt": sys_p,
                                    "user_prompt": user_p,
                                }
                            )
                        except Exception as exc:  # noqa: BLE001
                            counters["num_evaluator_errors"] += 1
                            err_msg = f"{type(exc).__name__}: {exc}"
                            logger.warning("Failed to build judge prompt for %s: %s", iid, err_msg)
                            inst_records.append(
                                {
                                    "instruction_id": iid,
                                    "category": cat,
                                    "score": 0.0,
                                    "loose": 0.0,
                                    "strict": False,
                                    "skipped_model_based": False,
                                    "error": err_msg,
                                }
                            )
                else:
                    score, err_msg = self._evaluate_rule_constraint(iid, kw_dict, response, language)
                    if err_msg is not None:
                        counters["num_evaluator_errors"] += 1
                    inst_records.append(
                        {
                            "instruction_id": iid,
                            "category": cat,
                            "score": score,
                            "loose": score,
                            "strict": bool(score >= STRICT_THRESHOLD),
                            "skipped_model_based": False,
                            "error": err_msg,
                        }
                    )

            prompt_entries.append(
                {
                    "key": key,
                    "split": split_name,
                    "language": language,
                    "base_language": base_lang,
                    "is_cross_lingual": cross_lingual,
                    "instruction_scores": inst_records,
                }
            )

        # Execute all batched model-based judge calls in one pass.
        if pending_judge_jobs:
            judge_outputs = self._dispatch_model_judge_tasks(pending_judge_jobs)
            for job, (raw_text, api_err) in zip(pending_judge_jobs, judge_outputs):
                rec = prompt_entries[job["row_idx"]]["instruction_scores"][job["constraint_idx"]]
                if api_err is not None:
                    counters["num_evaluator_errors"] += 1
                    rec["score"] = 0.0
                    rec["loose"] = 0.0
                    rec["strict"] = False
                    rec["error"] = api_err
                    rec["judge_raw"] = raw_text
                    continue

                score, valid = parse_judge_score_with_status(raw_text)
                if not valid:
                    counters["num_judge_parse_warnings"] += 1
                    if counters["num_judge_parse_warnings"] <= 10:
                        logger.warning(
                            "Invalid judge output %r for %s; falling back to 0.0",
                            raw_text,
                            job["instruction_id"],
                        )
                rec["score"] = score
                rec["loose"] = score
                rec["strict"] = bool(score >= STRICT_THRESHOLD)
                rec["judge_raw"] = raw_text

        # Finalize prompt-level strict/loose fields.
        for entry in prompt_entries:
            inst_list = entry["instruction_scores"]
            evaluated_scores = [
                float(x["score"])
                for x in inst_list
                if not x["skipped_model_based"] and x["score"] is not None
            ]
            skipped_count = sum(1 for x in inst_list if x["skipped_model_based"])
            entry["num_constraints_total"] = len(inst_list)
            entry["num_constraints_evaluated"] = len(evaluated_scores)
            entry["num_constraints_skipped"] = skipped_count
            entry["evaluated"] = len(evaluated_scores) > 0
            if evaluated_scores:
                entry["prompt_strict"] = (
                    1.0 if all(s >= STRICT_THRESHOLD for s in evaluated_scores) else 0.0
                )
                entry["prompt_loose"] = sum(evaluated_scores) / len(evaluated_scores)
            else:
                entry["prompt_strict"] = None
                entry["prompt_loose"] = None

        return prompt_entries, counters

    def evaluate_records(
        self,
        records: Sequence[Dict[str, Any]],
        *,
        split_name: str = "custom",
        details_output_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Evaluate an in-memory sequence of MaXIFE generation rows and compute full metrics."""
        prompt_entries, counters = self._evaluate_rows_internal(records, split_name=split_name)

        if details_output_path is not None:
            write_jsonl(details_output_path, prompt_entries)

        # Initialize all 11 categories and all 47 subcategories for consistent schema.
        cat_acc: Dict[str, Dict[str, Any]] = {
            cat: {"score_sum": 0.0, "strict_hits": 0, "count": 0, "skipped_count": 0}
            for cat in ALL_11_CATEGORIES
        }
        sub_acc: Dict[str, Dict[str, Any]] = {
            iid: {"score_sum": 0.0, "strict_hits": 0, "count": 0, "skipped_count": 0}
            for iid in sorted(self.instruction_classes.keys())
        }

        total_constraints = 0
        eval_constraints = 0
        skipped_constraints = 0
        eval_score_sum = 0.0
        eval_strict_hits = 0

        evaluated_prompts: List[Dict[str, Any]] = []
        skipped_all_model_prompts = 0

        for entry in prompt_entries:
            if entry["evaluated"]:
                evaluated_prompts.append(entry)
            else:
                skipped_all_model_prompts += 1

            for item in entry["instruction_scores"]:
                total_constraints += 1
                iid = item["instruction_id"]
                cat = item["category"]
                if cat not in cat_acc:
                    cat_acc[cat] = {
                        "score_sum": 0.0,
                        "strict_hits": 0,
                        "count": 0,
                        "skipped_count": 0,
                    }
                if iid not in sub_acc:
                    sub_acc[iid] = {
                        "score_sum": 0.0,
                        "strict_hits": 0,
                        "count": 0,
                        "skipped_count": 0,
                    }

                if item["skipped_model_based"]:
                    skipped_constraints += 1
                    cat_acc[cat]["skipped_count"] += 1
                    sub_acc[iid]["skipped_count"] += 1
                else:
                    score = float(item["score"])
                    is_strict = score >= STRICT_THRESHOLD
                    eval_constraints += 1
                    eval_score_sum += score
                    if is_strict:
                        eval_strict_hits += 1
                    cat_acc[cat]["count"] += 1
                    cat_acc[cat]["score_sum"] += score
                    if is_strict:
                        cat_acc[cat]["strict_hits"] += 1
                    sub_acc[iid]["count"] += 1
                    sub_acc[iid]["score_sum"] += score
                    if is_strict:
                        sub_acc[iid]["strict_hits"] += 1

        inst_loose = eval_score_sum / eval_constraints if eval_constraints > 0 else 0.0
        inst_strict = eval_strict_hits / eval_constraints if eval_constraints > 0 else 0.0
        n_eval_prompts = len(evaluated_prompts)
        prompt_strict_acc = (
            sum(float(p["prompt_strict"]) for p in evaluated_prompts) / n_eval_prompts
            if n_eval_prompts > 0
            else 0.0
        )
        prompt_loose = (
            sum(float(p["prompt_loose"]) for p in evaluated_prompts) / n_eval_prompts
            if n_eval_prompts > 0
            else 0.0
        )

        category_scores = {
            cat: {
                "strict": round(st["strict_hits"] / st["count"], 6) if st["count"] > 0 else None,
                "loose": round(st["score_sum"] / st["count"], 6) if st["count"] > 0 else None,
                "count": st["count"],
                "skipped_count": st["skipped_count"],
            }
            for cat, st in cat_acc.items()
        }
        subcategory_scores = {
            iid: {
                "strict": round(st["strict_hits"] / st["count"], 6) if st["count"] > 0 else None,
                "loose": round(st["score_sum"] / st["count"], 6) if st["count"] > 0 else None,
                "count": st["count"],
                "skipped_count": st["skipped_count"],
            }
            for iid, st in sub_acc.items()
        }

        bootstrap_ci = compute_prompt_cluster_bootstrap_ci(
            evaluated_prompts,
            n_boot=self.n_boot,
            seed=self.seed,
        )

        base_lang = split_base_language(split_name)
        spec = MAXIFE_LANGUAGES.get(base_lang)

        return {
            "split": split_name,
            "base_language": base_lang,
            "maxife_code": spec.maxife_code if spec else None,
            "resource_tier": spec.resource_tier if spec else None,
            "aya_exposure": (
                ("seen_in_aya" if spec.aya_code is not None else "unseen_zero_shot")
                if spec
                else None
            ),
            "transfer_mode": "cross_lingual" if is_cross_lingual_split(split_name) else "monolingual",
            "judge_mode": self.judge_mode,
            "judge_model": None if self.judge_mode == "rule_only" else self.judge_model,
            "num_prompts_total": len(prompt_entries),
            "num_prompts_evaluated": n_eval_prompts,
            "num_prompts_skipped_all_model_based": skipped_all_model_prompts,
            "num_constraints_total": total_constraints,
            "num_constraints_evaluated": eval_constraints,
            "num_constraints_skipped_model_based": skipped_constraints,
            "num_evaluator_errors": counters["num_evaluator_errors"],
            "num_judge_parse_warnings": counters["num_judge_parse_warnings"],
            "instruction_strict_score": round(inst_strict, 6),
            "instruction_loose_score": round(inst_loose, 6),
            "prompt_strict_accuracy": round(prompt_strict_acc, 6),
            "prompt_loose_score": round(prompt_loose, 6),
            "bootstrap_ci_95": bootstrap_ci,
            "category_scores": category_scores,
            "subcategory_scores": subcategory_scores,
            "details_path": str(details_output_path) if details_output_path is not None else None,
        }

    def _enrich_rows_with_reference(
        self, rows: List[Dict[str, Any]], split_name: str
    ) -> List[Dict[str, Any]]:
        """Fill missing instruction_id/kwargs/language from official MaXIFE input split if needed."""
        needs_ref = any(
            ("instruction_id" not in r or "kwargs" not in r or "language" not in r) for r in rows
        )
        if not needs_ref:
            return rows

        ref_path = get_split_input_path(self.maxife_dir, split_name)
        if not ref_path.is_file():
            return rows

        ref_by_key = {str(r["key"]): r for r in read_jsonl(ref_path) if "key" in r}
        enriched: List[Dict[str, Any]] = []
        for row in rows:
            ref = ref_by_key.get(str(row.get("key")))
            if ref is None:
                enriched.append(row)
                continue
            merged = dict(ref)
            merged.update(row)
            enriched.append(merged)
        return enriched

    def evaluate_split(
        self,
        generations_path: str | Path,
        *,
        split_name: Optional[str] = None,
        details_output_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Evaluate a single ``<split>.jsonl`` generation file."""
        gen_path = Path(generations_path)
        if not gen_path.is_file():
            raise FileNotFoundError(f"Generation file not found: {gen_path}")
        resolved_split = split_name or gen_path.stem
        rows = read_jsonl(gen_path)
        rows = self._enrich_rows_with_reference(rows, resolved_split)
        return self.evaluate_records(
            rows,
            split_name=resolved_split,
            details_output_path=details_output_path,
        )

    def evaluate_directory(
        self,
        generations_dir: str | Path,
        output_dir: str | Path,
        *,
        languages: Optional[Sequence[str]] = None,
        skip_missing: bool = False,
    ) -> Dict[str, Any]:
        """Evaluate all requested splits in ``generations_dir`` and write summary reports."""
        gen_dir = Path(generations_dir)
        out_dir = ensure_dir(output_dir)

        if languages is not None:
            split_names = _expand_language_args(languages)
        else:
            known = set(MAXIFE_LANGUAGES.keys()) | set(ALL_CROSS_LINGUAL_SPLITS)
            split_names = sorted(
                p.stem for p in gen_dir.glob("*.jsonl") if p.stem in known
            )
            if not split_names:
                raise FileNotFoundError(
                    f"No recognized MaXIFE split JSONL files found in '{gen_dir}'."
                )

        split_results: Dict[str, Dict[str, Any]] = {}
        missing_splits: List[str] = []

        for split in split_names:
            gen_file = gen_dir / f"{split}.jsonl"
            if not gen_file.is_file():
                if skip_missing:
                    missing_splits.append(split)
                    continue
                raise FileNotFoundError(
                    f"Missing generation file for split '{split}': {gen_file}"
                )
            details_file = out_dir / f"{split}_details.jsonl"
            split_results[split] = self.evaluate_split(
                gen_file,
                split_name=split,
                details_output_path=details_file,
            )

        evaluated_splits = list(split_results.keys())
        mono_splits = [s for s in evaluated_splits if not is_cross_lingual_split(s)]
        cross_splits = [s for s in evaluated_splits if is_cross_lingual_split(s)]

        def _by_tier(pool: Sequence[str]) -> Dict[str, Dict[str, Any]]:
            return {
                tier: _macro_average_splits(
                    split_results,
                    [
                        s
                        for s in pool
                        if split_base_language(s) in MAXIFE_LANGUAGES
                        and MAXIFE_LANGUAGES[split_base_language(s)].resource_tier == tier
                    ],
                )
                for tier in ("high", "mid", "low")
            }

        def _by_aya(pool: Sequence[str]) -> Dict[str, Dict[str, Any]]:
            return {
                "seen_in_aya": _macro_average_splits(
                    split_results,
                    [
                        s
                        for s in pool
                        if split_base_language(s) in MAXIFE_LANGUAGES
                        and MAXIFE_LANGUAGES[split_base_language(s)].aya_code is not None
                    ],
                ),
                "unseen_zero_shot": _macro_average_splits(
                    split_results,
                    [
                        s
                        for s in pool
                        if split_base_language(s) in MAXIFE_LANGUAGES
                        and MAXIFE_LANGUAGES[split_base_language(s)].aya_code is None
                    ],
                ),
            }

        # Category macro-averages across evaluated splits
        category_macro: Dict[str, Dict[str, Any]] = {}
        for cat in ALL_11_CATEGORIES:
            strict_vals = [
                float(split_results[s]["category_scores"][cat]["strict"])
                for s in evaluated_splits
                if split_results[s]["category_scores"][cat]["strict"] is not None
            ]
            loose_vals = [
                float(split_results[s]["category_scores"][cat]["loose"])
                for s in evaluated_splits
                if split_results[s]["category_scores"][cat]["loose"] is not None
            ]
            total_cnt = sum(
                int(split_results[s]["category_scores"][cat]["count"])
                for s in evaluated_splits
            )
            total_skip = sum(
                int(split_results[s]["category_scores"][cat]["skipped_count"])
                for s in evaluated_splits
            )
            category_macro[cat] = {
                "strict": round(sum(strict_vals) / len(strict_vals), 6) if strict_vals else None,
                "loose": round(sum(loose_vals) / len(loose_vals), 6) if loose_vals else None,
                "count": total_cnt,
                "skipped_count": total_skip,
            }

        aggregates: Dict[str, Any] = {
            "overall": _macro_average_splits(split_results, evaluated_splits),
            "by_transfer_mode": {
                "monolingual": _macro_average_splits(split_results, mono_splits),
                "cross_lingual": _macro_average_splits(split_results, cross_splits),
            },
            "by_resource_tier": _by_tier(evaluated_splits),
            "by_aya_exposure": _by_aya(evaluated_splits),
            "monolingual_by_resource_tier": _by_tier(mono_splits),
            "cross_lingual_by_resource_tier": _by_tier(cross_splits),
            "monolingual_by_aya_exposure": _by_aya(mono_splits),
            "cross_lingual_by_aya_exposure": _by_aya(cross_splits),
            "category_macro": category_macro,
        }

        totals = {
            "num_splits_evaluated": len(evaluated_splits),
            "num_splits_missing": len(missing_splits),
            "num_prompts_total": sum(r["num_prompts_total"] for r in split_results.values()),
            "num_prompts_evaluated": sum(r["num_prompts_evaluated"] for r in split_results.values()),
            "num_prompts_skipped_all_model_based": sum(
                r["num_prompts_skipped_all_model_based"] for r in split_results.values()
            ),
            "num_constraints_total": sum(r["num_constraints_total"] for r in split_results.values()),
            "num_constraints_evaluated": sum(
                r["num_constraints_evaluated"] for r in split_results.values()
            ),
            "num_constraints_skipped_model_based": sum(
                r["num_constraints_skipped_model_based"] for r in split_results.values()
            ),
            "num_evaluator_errors": sum(r["num_evaluator_errors"] for r in split_results.values()),
            "num_judge_parse_warnings": sum(
                r["num_judge_parse_warnings"] for r in split_results.values()
            ),
        }

        summary = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "maxife_dir": str(self.maxife_dir),
            "generations_dir": str(gen_dir),
            "output_dir": str(out_dir),
            "judge_mode": self.judge_mode,
            "judge_model": None if self.judge_mode == "rule_only" else self.judge_model,
            "judge_backend": self.judge_backend if self.judge_mode == "local_judge" else None,
            "seed": self.seed,
            "n_boot": self.n_boot,
            "missing_splits": missing_splits,
            "totals": totals,
            "overall": aggregates["overall"],
            "resource_tiers": aggregates["by_resource_tier"],
            "transfer_splits": {
                "seen_in_aya": aggregates["by_aya_exposure"]["seen_in_aya"],
                "unseen_transfer": aggregates["by_aya_exposure"]["unseen_zero_shot"],
                "unseen_zero_shot": aggregates["by_aya_exposure"]["unseen_zero_shot"],
            },
            "split_types": aggregates["by_transfer_mode"],
            "aggregates": aggregates,
            "splits": split_results,
            "per_split": split_results,
        }

        self._write_summary_outputs(summary, out_dir)
        return summary

    def _write_summary_outputs(self, summary: Dict[str, Any], out_dir: Path) -> None:
        # 1. summary.json
        json_path = out_dir / "summary.json"
        with open(json_path, "w", encoding="utf-8") as fp:
            json.dump(summary, fp, ensure_ascii=False, indent=2)

        # 2. summary.csv
        csv_path = out_dir / "summary.csv"
        fieldnames = [
            "row_type",
            "split",
            "base_language",
            "resource_tier",
            "aya_exposure",
            "transfer_mode",
            "num_prompts_evaluated",
            "num_constraints_evaluated",
            "num_constraints_skipped_model_based",
            "instruction_strict_score",
            "inst_strict_ci_low",
            "inst_strict_ci_high",
            "instruction_loose_score",
            "inst_loose_ci_low",
            "inst_loose_ci_high",
            "prompt_strict_accuracy",
            "prompt_strict_ci_low",
            "prompt_strict_ci_high",
            "prompt_loose_score",
            *[f"cat_{cat}_loose" for cat in ALL_11_CATEGORIES],
        ]
        with open(csv_path, "w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            writer.writeheader()
            for split, res in summary["splits"].items():
                ci = res["bootstrap_ci_95"]
                row = {
                    "row_type": "split",
                    "split": split,
                    "base_language": res["base_language"],
                    "resource_tier": res["resource_tier"] or "",
                    "aya_exposure": res["aya_exposure"] or "",
                    "transfer_mode": res["transfer_mode"],
                    "num_prompts_evaluated": res["num_prompts_evaluated"],
                    "num_constraints_evaluated": res["num_constraints_evaluated"],
                    "num_constraints_skipped_model_based": res[
                        "num_constraints_skipped_model_based"
                    ],
                    "instruction_strict_score": res["instruction_strict_score"],
                    "inst_strict_ci_low": ci["instruction_strict_score"]["low"],
                    "inst_strict_ci_high": ci["instruction_strict_score"]["high"],
                    "instruction_loose_score": res["instruction_loose_score"],
                    "inst_loose_ci_low": ci["instruction_loose_score"]["low"],
                    "inst_loose_ci_high": ci["instruction_loose_score"]["high"],
                    "prompt_strict_accuracy": res["prompt_strict_accuracy"],
                    "prompt_strict_ci_low": ci["prompt_strict_accuracy"]["low"],
                    "prompt_strict_ci_high": ci["prompt_strict_accuracy"]["high"],
                    "prompt_loose_score": res["prompt_loose_score"],
                }
                for cat in ALL_11_CATEGORIES:
                    val = res["category_scores"][cat]["loose"]
                    row[f"cat_{cat}_loose"] = "" if val is None else val
                writer.writerow(row)

            agg = summary["aggregates"]
            agg_rows: List[Tuple[str, Dict[str, Any]]] = [
                ("macro:overall", agg["overall"]),
                ("macro:monolingual", agg["by_transfer_mode"]["monolingual"]),
                ("macro:cross_lingual", agg["by_transfer_mode"]["cross_lingual"]),
                ("macro:tier_high", agg["by_resource_tier"]["high"]),
                ("macro:tier_mid", agg["by_resource_tier"]["mid"]),
                ("macro:tier_low", agg["by_resource_tier"]["low"]),
                ("macro:seen_in_aya", agg["by_aya_exposure"]["seen_in_aya"]),
                ("macro:unseen_zero_shot", agg["by_aya_exposure"]["unseen_zero_shot"]),
            ]
            for label, item in agg_rows:
                if item["num_splits"] == 0:
                    continue
                writer.writerow(
                    {
                        "row_type": "aggregate",
                        "split": label,
                        "base_language": "",
                        "resource_tier": "",
                        "aya_exposure": "",
                        "transfer_mode": "",
                        "num_prompts_evaluated": "",
                        "num_constraints_evaluated": "",
                        "num_constraints_skipped_model_based": "",
                        "instruction_strict_score": item["instruction_strict_score"],
                        "inst_strict_ci_low": "",
                        "inst_strict_ci_high": "",
                        "instruction_loose_score": item["instruction_loose_score"],
                        "inst_loose_ci_low": "",
                        "inst_loose_ci_high": "",
                        "prompt_strict_accuracy": item["prompt_strict_accuracy"],
                        "prompt_strict_ci_low": "",
                        "prompt_strict_ci_high": "",
                        "prompt_loose_score": item["prompt_loose_score"],
                    }
                )

        # 3. summary.md
        md_path = out_dir / "summary.md"
        md_path.write_text(_render_summary_markdown(summary), encoding="utf-8")


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.2f}%"


def _fmt_pct_ci(val: float, ci: Dict[str, Any]) -> str:
    return f"{val * 100:.2f}% [{ci['low'] * 100:.2f}, {ci['high'] * 100:.2f}]"


def _render_summary_markdown(summary: Dict[str, Any]) -> str:
    totals = summary["totals"]
    agg = summary["aggregates"]
    lines: List[str] = [
        "# MaXIFE Evaluation Summary",
        "",
        f"- **Judge mode**: `{summary['judge_mode']}`"
        + (f" (`{summary['judge_model']}`)" if summary["judge_model"] else ""),
        f"- **Splits evaluated**: {totals['num_splits_evaluated']} "
        f"(prompts evaluated: {totals['num_prompts_evaluated']}/{totals['num_prompts_total']})",
        f"- **Constraints**: evaluated={totals['num_constraints_evaluated']}, "
        f"skipped_model_based={totals['num_constraints_skipped_model_based']}, "
        f"errors={totals['num_evaluator_errors']}, "
        f"judge_parse_warnings={totals['num_judge_parse_warnings']}",
        f"- **Bootstrap**: 95% prompt-cluster CI (`n_boot={summary['n_boot']}`, `seed={summary['seed']}`)",
        "",
        "## Macro-Average Aggregates",
        "",
        "| Group | Splits | Inst Strict | Inst Loose | Prompt Strict | Prompt Loose |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    def _add_agg_row(label: str, item: Dict[str, Any]) -> None:
        if item["num_splits"] == 0:
            return
        lines.append(
            f"| {label} | {item['num_splits']} | "
            f"{_fmt_pct(item['instruction_strict_score'])} | "
            f"{_fmt_pct(item['instruction_loose_score'])} | "
            f"{_fmt_pct(item['prompt_strict_accuracy'])} | "
            f"{_fmt_pct(item['prompt_loose_score'])} |"
        )

    _add_agg_row("**Overall**", agg["overall"])
    _add_agg_row("Monolingual", agg["by_transfer_mode"]["monolingual"])
    _add_agg_row("Cross-lingual", agg["by_transfer_mode"]["cross_lingual"])
    _add_agg_row("Resource: High", agg["by_resource_tier"]["high"])
    _add_agg_row("Resource: Mid", agg["by_resource_tier"]["mid"])
    _add_agg_row("Resource: Low", agg["by_resource_tier"]["low"])
    _add_agg_row("Aya: Seen", agg["by_aya_exposure"]["seen_in_aya"])
    _add_agg_row("Aya: Zero-shot Unseen", agg["by_aya_exposure"]["unseen_zero_shot"])

    lines.extend(
        [
            "",
            "## Per-Split Results (95% Cluster-Bootstrap CI)",
            "",
            "| Split | Tier | Aya | Mode | Eval Prompts | Inst Strict (95% CI) | Inst Loose (95% CI) | Prompt Strict (95% CI) | Prompt Loose |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for split, res in summary["splits"].items():
        ci = res["bootstrap_ci_95"]
        lines.append(
            f"| `{split}` | {res['resource_tier'] or '—'} | {res['aya_exposure'] or '—'} | "
            f"{res['transfer_mode']} | {res['num_prompts_evaluated']} | "
            f"{_fmt_pct_ci(res['instruction_strict_score'], ci['instruction_strict_score'])} | "
            f"{_fmt_pct_ci(res['instruction_loose_score'], ci['instruction_loose_score'])} | "
            f"{_fmt_pct_ci(res['prompt_strict_accuracy'], ci['prompt_strict_accuracy'])} | "
            f"{_fmt_pct(res['prompt_loose_score'])} |"
        )

    lines.extend(
        [
            "",
            "## Category Breakdown (Macro across Splits)",
            "",
            "| Category | Evaluated | Skipped | Strict | Loose |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for cat in ALL_11_CATEGORIES:
        st = agg["category_macro"][cat]
        lines.append(
            f"| `{cat}` | {st['count']} | {st['skipped_count']} | "
            f"{_fmt_pct(st['strict'])} | {_fmt_pct(st['loose'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate generated MaXIFE responses using official MaXIFE evaluators."
    )
    parser.add_argument(
        "--maxife-dir",
        type=str,
        default="third_party/MaXIFE",
        help="Path to official OPPO-Mente-Lab/MaXIFE repository.",
    )
    parser.add_argument(
        "--generations-dir",
        type=str,
        required=True,
        help="Directory containing <split>.jsonl generation files.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write <split>_details.jsonl, summary.json, summary.csv, summary.md.",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=None,
        help="Language names or presets (e.g., mvp6, mvp8, cross6, all_mono). Omit to auto-discover.",
    )
    parser.add_argument(
        "--judge-mode",
        choices=VALID_JUDGE_MODES,
        default="rule_only",
        help="Evaluation mode for model-based constraints.",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="Judge model ID (e.g., Qwen/Qwen2.5-7B-Instruct or gpt-4o).",
    )
    parser.add_argument(
        "--judge-backend",
        choices=VALID_JUDGE_BACKENDS,
        default="hf",
        help="Backend for local_judge mode.",
    )
    parser.add_argument(
        "--judge-batch-size",
        type=int,
        default=8,
        help="Batch size for local_judge inference.",
    )
    parser.add_argument(
        "--judge-max-new-tokens",
        type=int,
        default=16,
        help="Maximum generated tokens per judge query.",
    )
    parser.add_argument(
        "--judge-dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
        help="Weight dtype for local_judge mode.",
    )
    parser.add_argument(
        "--judge-use-4bit",
        action="store_true",
        help="Load local HF judge in 4-bit NF4 quantization.",
    )
    parser.add_argument(
        "--api-base-url",
        type=str,
        default=None,
        help="Optional custom OpenAI-compatible base URL for openai_api mode.",
    )
    parser.add_argument(
        "--api-key-env",
        type=str,
        default="OPENAI_API_KEY",
        help="Environment variable holding the API key for openai_api mode.",
    )
    parser.add_argument(
        "--auto-clone",
        action="store_true",
        help="Clone OPPO-Mente-Lab/MaXIFE automatically if missing.",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip splits whose generation files are absent instead of raising.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for prompt-cluster bootstrap confidence intervals.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=1000,
        help="Number of bootstrap replicates for 95%% confidence intervals.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    evaluator = MaXIFEEvaluator(
        args.maxife_dir,
        judge_mode=args.judge_mode,
        judge_model=args.judge_model,
        judge_backend=args.judge_backend,
        judge_batch_size=args.judge_batch_size,
        judge_max_new_tokens=args.judge_max_new_tokens,
        judge_dtype=args.judge_dtype,
        judge_use_4bit=args.judge_use_4bit,
        api_base_url=args.api_base_url,
        api_key_env=args.api_key_env,
        auto_clone=args.auto_clone,
        seed=args.seed,
        n_boot=args.n_boot,
    )
    summary = evaluator.evaluate_directory(
        args.generations_dir,
        args.output_dir,
        languages=args.languages,
        skip_missing=args.skip_missing,
    )
    overall = summary["aggregates"]["overall"]
    logger.info(
        "Evaluation complete (%d splits): InstStrict=%s, InstLoose=%s, PromptStrict=%s",
        overall["num_splits"],
        _fmt_pct(overall["instruction_strict_score"]),
        _fmt_pct(overall["instruction_loose_score"]),
        _fmt_pct(overall["prompt_strict_accuracy"]),
    )
    return summary


if __name__ == "__main__":
    main()
