"""Crash-proof, resumable MaXIFE response generator for Google Colab Pro+ (L4/A100/T4).

Features:
  - Supports base Hugging Face models, optional PEFT LoRA adapters, optional
    ``merge_and_unload()`` merging, and both ``hf`` and ``vllm`` backends.
  - Crash-proof incremental resume: reads already-completed ``key``s from
    ``<output_dir>/<split>.jsonl``, repairs truncated trailing crash lines if
    necessary, skips completed prompts, and flushes every finished batch via
    ``append_jsonl``.
  - Records full GPU and throughput telemetry to ``<output_dir>/gen_telemetry.json``.
  - Pure-Python module import: heavy ML dependencies (``torch``, ``transformers``,
    ``peft``, ``vllm``) are lazily imported only inside execution runners so CLI
    parsing, prompt filtering, and resume helpers can be tested cleanly anywhere.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from maxife_lab.config import (
    ProgressReporter,
    append_jsonl,
    detect_gpu_profile,
    ensure_dir,
    read_jsonl,
    resolve_language_list,
    set_global_seed,
)
from maxife_lab.maxife_bridge import (
    ensure_maxife_repo,
    get_split_input_path,
    is_model_based_instruction,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
VALID_BACKENDS = ("hf", "vllm")
VALID_PROMPT_FILTERS = ("all", "has_rule", "pure_rule")
VALID_DTYPES = ("auto", "bfloat16", "float16", "float32")
DEFAULT_VLLM_CHUNK_SIZE = 128


def _expand_language_args(languages: Sequence[str]) -> List[str]:
    expanded: List[str] = []
    for item in languages:
        for token in str(item).split(","):
            tok = token.strip()
            if tok:
                expanded.append(tok)
    return resolve_language_list(expanded)


def filter_prompts(
    rows: Sequence[Dict[str, Any]],
    prompt_filter: str = "all",
    max_samples: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Filter MaXIFE input rows by constraint type and optional sample cap.

    Modes:
      - ``all``: keep every row.
      - ``has_rule``: keep rows with >=1 rule-based constraint.
      - ``pure_rule``: keep rows whose constraints are all rule-based (and non-empty).
    """
    if prompt_filter not in VALID_PROMPT_FILTERS:
        raise ValueError(
            f"Invalid prompt_filter '{prompt_filter}'. Expected one of {VALID_PROMPT_FILTERS}."
        )
    if max_samples is not None and max_samples < 0:
        raise ValueError(f"max_samples must be non-negative, got {max_samples}.")

    if prompt_filter == "all":
        selected = list(rows)
    elif prompt_filter == "has_rule":
        selected = [
            row
            for row in rows
            if any(not is_model_based_instruction(iid) for iid in (row.get("instruction_id") or []))
        ]
    else:  # pure_rule
        selected = [
            row
            for row in rows
            if (row.get("instruction_id") or [])
            and all(not is_model_based_instruction(iid) for iid in row["instruction_id"])
        ]

    if max_samples is not None:
        selected = selected[:max_samples]
    return selected


def load_completed_keys(output_path: str | Path) -> Set[str]:
    """Read an existing JSONL output file and return stringified keys of completed rows.

    Resilient to truncated/corrupted crash lines: logs a warning and skips malformed
    lines without raising.
    """
    path = Path(output_path)
    if not path.is_file():
        return set()

    completed: Set[str] = set()
    with open(path, "r", encoding="utf-8") as fp:
        for line_no, raw_line in enumerate(fp, 1):
            text = raw_line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError:
                logger.warning(
                    "Skipping malformed JSON line at %s:%d during resume scan.", path, line_no
                )
                continue
            if isinstance(record, dict) and "key" in record:
                completed.add(str(record["key"]))
    return completed


def repair_jsonl_if_corrupted(output_path: str | Path) -> Tuple[Set[str], int]:
    """Ensure an existing JSONL file ends cleanly and has no corrupted crash lines.

    Returns ``(completed_keys, dropped_corrupt_lines)``. When corruption or a missing
    trailing newline is detected, rewrites the valid prefix atomically before new
    batches are appended so appended records can never glue onto a partial line.
    """
    path = Path(output_path)
    if not path.is_file():
        return set(), 0

    raw_bytes = path.read_bytes()
    if not raw_bytes:
        return set(), 0

    valid_lines: List[str] = []
    completed: Set[str] = set()
    dropped = 0
    raw_text = raw_bytes.decode("utf-8", errors="replace")

    for line_no, line in enumerate(raw_text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            record = json.loads(stripped)
        except json.JSONDecodeError:
            dropped += 1
            logger.warning("Dropping corrupted partial JSON line at %s:%d.", path, line_no)
            continue
        if isinstance(record, dict) and "key" in record:
            completed.add(str(record["key"]))
            valid_lines.append(stripped)
        else:
            dropped += 1

    needs_rewrite = dropped > 0 or not raw_bytes.endswith(b"\n")
    if needs_rewrite:
        tmp_path = path.with_suffix(path.suffix + ".repair.tmp")
        with open(tmp_path, "w", encoding="utf-8") as fp:
            for ln in valid_lines:
                fp.write(ln + "\n")
            fp.flush()
        tmp_path.replace(path)

    return completed, dropped


def select_pending_rows(
    rows: Sequence[Dict[str, Any]],
    completed_keys: Set[str],
) -> List[Dict[str, Any]]:
    """Return rows whose ``key`` has not yet been completed, preserving deterministic order."""
    pending: List[Dict[str, Any]] = []
    seen_pending: Set[str] = set()
    for idx, row in enumerate(rows):
        key_str = str(row.get("key", idx))
        if key_str in completed_keys or key_str in seen_pending:
            continue
        seen_pending.add(key_str)
        pending.append(row)
    return pending


def sort_rows_by_prompt_length(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group similar lengths for HF left padding without changing the input or tie order."""
    return sorted(rows, key=lambda row: len(row.get("prompt", "")))


def iter_batches_with_oom_retry(
    rows: Sequence[Dict[str, Any]],
    batch_size: int,
    generate_batch: Callable[[Sequence[Dict[str, Any]]], List[Dict[str, Any]]],
    *,
    oom_error: type[Exception],
    empty_cache: Callable[[], None],
) -> Iterator[Tuple[List[Dict[str, Any]], int]]:
    """Yield successful batches and the current limit. Never advance past a failed batch."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    start = 0
    while start < len(rows):
        batch = rows[start : start + batch_size]
        try:
            results = generate_batch(batch)
        except oom_error:
            if batch_size == 1:
                raise
            batch_size = max(1, len(batch) // 2)
            logger.warning("CUDA OOM on %d prompts. Retrying with batch size %d.", len(batch), batch_size)
        else:
            if len(results) != len(batch):
                raise ValueError("Generation returned an unexpected number of responses.")
            yield results, batch_size
            start += len(batch)
            continue
        # Leave the exception handler first so its traceback releases the failed tensors.
        gc.collect()
        empty_cache()


def format_chat_messages(
    prompt: str,
    system_prompt: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Build standard chat messages passed to ``tokenizer.apply_chat_template``."""
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    return messages


def build_output_record(
    row: Dict[str, Any],
    response: str,
    *,
    model_name: str,
    adapter_path: Optional[str] = None,
    gen_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Combine original MaXIFE row fields with the generated response and minimal metadata."""
    out = dict(row)
    out["response"] = response
    out["model_name"] = model_name
    if adapter_path is not None:
        out["adapter_path"] = str(adapter_path)
    if gen_tokens is not None:
        out["gen_tokens"] = int(gen_tokens)
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Crash-proof, resumable MaXIFE response generator (HF / vLLM)."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_MODEL_NAME,
        help=f"Hugging Face base model ID or local path (default: {DEFAULT_MODEL_NAME}).",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        default=None,
        help="Optional PEFT LoRA adapter directory.",
    )
    parser.add_argument(
        "--merge-adapter",
        action="store_true",
        help="Call merge_and_unload() before generation (required for --backend vllm with adapter).",
    )
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default="hf",
        help="Inference backend: 'hf' (transformers) or 'vllm'.",
    )
    parser.add_argument(
        "--maxife-dir",
        type=str,
        default="third_party/MaXIFE",
        help="Path to official OPPO-Mente-Lab/MaXIFE repository.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write <split>.jsonl generations and gen_telemetry.json.",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["mvp6"],
        help="Language names or presets (e.g., mvp6, mvp8, cross6, all_mono).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on prompts per split after filtering (e.g., 50 for smoke runs).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="HF generation batch size (default: auto-selected via detect_gpu_profile()).",
    )
    parser.add_argument(
        "--sort-by-length",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sort pending HF prompts by character length to reduce padding (default: on).",
    )
    parser.add_argument(
        "--vllm-chunk-size",
        type=int,
        default=DEFAULT_VLLM_CHUNK_SIZE,
        help="Prompts submitted to vLLM per resumable JSONL write (default: 128).",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=1024,
        help="Maximum new tokens to generate per prompt (default: 1024).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 = greedy deterministic decoding).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=1.0,
        help="Nucleus sampling top_p (used only when temperature > 0).",
    )
    parser.add_argument(
        "--dtype",
        choices=VALID_DTYPES,
        default="auto",
        help="Model precision dtype (default: auto from GPU capabilities).",
    )
    parser.add_argument(
        "--use-4bit",
        action="store_true",
        help="Load base model with 4-bit NF4 quantization (HF backend).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Global RNG seed (default: 42).",
    )
    parser.add_argument(
        "--prompt-filter",
        choices=VALID_PROMPT_FILTERS,
        default="all",
        help="Filter MaXIFE prompts: 'all' (795), 'has_rule' (>=1 rule), or 'pure_rule' (555).",
    )
    parser.add_argument(
        "--rule-only-prompts",
        action="store_true",
        help="Convenience alias for --prompt-filter has_rule when --prompt-filter is 'all'.",
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help="Optional system prompt prepended to each chat conversation.",
    )
    parser.add_argument(
        "--auto-clone",
        action="store_true",
        help="Auto-clone OPPO-Mente-Lab/MaXIFE if missing.",
    )
    parser.add_argument(
        "--vllm-gpu-memory-utilization",
        type=float,
        default=0.88,
        help="GPU memory utilization fraction for vLLM backend (default: 0.88).",
    )
    parser.add_argument(
        "--vllm-max-model-len",
        type=int,
        default=None,
        help="Optional max_model_len cap for vLLM backend.",
    )
    return parser


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.rule_only_prompts and args.prompt_filter == "all":
        args.prompt_filter = "has_rule"
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be a positive integer.")
    if args.vllm_chunk_size <= 0:
        parser.error("--vllm-chunk-size must be a positive integer.")
    if args.max_samples is not None and args.max_samples < 0:
        parser.error("--max-samples must be non-negative.")
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens must be a positive integer.")
    if args.temperature < 0.0:
        parser.error("--temperature must be >= 0.0.")
    args.resolved_languages = _expand_language_args(args.languages)
    return args


def _resolve_dtype_name(requested_dtype: str, gpu_profile: Dict[str, Any]) -> str:
    if requested_dtype == "auto":
        return str(gpu_profile["recommended_dtype"])
    return requested_dtype


def _write_telemetry(output_dir: Path, telemetry: Dict[str, Any]) -> Path:
    path = output_dir / "gen_telemetry.json"
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as fp:
        json.dump(telemetry, fp, ensure_ascii=False, indent=2)
    tmp.replace(path)
    return path


def _load_hf_model_and_tokenizer(
    *,
    model_name: str,
    adapter_path: Optional[str],
    merge_adapter: bool,
    dtype_name: str,
    use_4bit: bool,
) -> Tuple[Any, Any, float, float]:
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map.get(dtype_name, torch.float32)

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    load_kwargs: Dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "device_map": "auto" if torch.cuda.is_available() else None,
    }
    if use_4bit:
        from transformers import BitsAndBytesConfig  # type: ignore

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, attn_implementation="sdpa", **load_kwargs
        )
    except (TypeError, ValueError, ImportError, RuntimeError, AttributeError) as exc:
        # Only retry attention compatibility failures, never unrelated model loading errors.
        message = str(exc).lower()
        attention_terms = (
            "sdpa", "attn_implementation", "scaled_dot_product_attention", "scaled dot product attention",
        )
        if not any(term in message for term in attention_terms):
            raise
        logger.warning("SDPA unavailable (%s). Loading with default attention.", exc)
        model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model_load_time_s = time.perf_counter() - t0

    adapter_load_time_s = 0.0
    if adapter_path:
        from peft import PeftModel  # type: ignore

        ta0 = time.perf_counter()
        model = PeftModel.from_pretrained(model, adapter_path)
        if merge_adapter:
            if use_4bit:
                logger.warning(
                    "Ignoring --merge-adapter because --use-4bit quantized base models "
                    "cannot be cleanly merged in place."
                )
            else:
                model = model.merge_and_unload()
        adapter_load_time_s = time.perf_counter() - ta0

    model.eval()
    return tokenizer, model, model_load_time_s, adapter_load_time_s


def _run_hf_generation(
    args: argparse.Namespace,
    splits: Sequence[str],
    maxife_dir: Path,
    output_dir: Path,
    gpu_profile: Dict[str, Any],
    batch_size: int,
    dtype_name: str,
) -> Dict[str, Any]:
    import torch  # type: ignore

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer, model, model_load_s, adapter_load_s = _load_hf_model_and_tokenizer(
        model_name=args.model_name,
        adapter_path=args.adapter_path,
        merge_adapter=args.merge_adapter,
        dtype_name=dtype_name,
        use_4bit=args.use_4bit,
    )

    gen_kwargs: Dict[str, Any] = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0.0,
        "pad_token_id": tokenizer.pad_token_id,
    }
    if args.temperature > 0.0:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"] = args.top_p
    elif hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    def generate_batch(batch: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        chat_prompts = [
            tokenizer.apply_chat_template(
                format_chat_messages(row["prompt"], args.system_prompt),
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch
        ]
        encoded = tokenizer(chat_prompts, return_tensors="pt", padding=True)
        encoded = {k: v.to(model.device) for k, v in encoded.items()}
        prompt_len = encoded["input_ids"].shape[1]

        with torch.inference_mode():
            output_ids = model.generate(**encoded, **gen_kwargs)

        new_ids = output_ids[:, prompt_len:].tolist()
        pad_id = tokenizer.pad_token_id
        eos_id = tokenizer.eos_token_id

        token_counts: List[int] = []
        for ids_list in new_ids:
            # Count tokens up to first EOS or excluding trailing pads
            count = 0
            for tok in ids_list:
                if pad_id is not None and tok == pad_id and tok != eos_id:
                    continue
                count += 1
                if eos_id is not None and tok == eos_id:
                    break
            token_counts.append(count)

        responses = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
        return [
            build_output_record(
                row,
                resp.strip(),
                model_name=args.model_name,
                adapter_path=args.adapter_path,
                gen_tokens=tok_cnt,
            )
            for row, resp, tok_cnt in zip(batch, responses, token_counts)
        ]

    cur_batch_size = batch_size
    gen_start = time.perf_counter()
    total_prompts_in_splits = 0
    total_resumed_skipped = 0
    total_generated = 0
    total_new_tokens = 0
    per_split_stats: Dict[str, Dict[str, Any]] = {}

    for split in splits:
        input_path = get_split_input_path(maxife_dir, split)
        if not input_path.is_file():
            raise FileNotFoundError(f"Official MaXIFE split file not found: {input_path}")

        all_rows = filter_prompts(
            read_jsonl(input_path),
            prompt_filter=args.prompt_filter,
            max_samples=args.max_samples,
        )
        out_path = output_dir / f"{split}.jsonl"
        completed_keys, dropped_corrupt = repair_jsonl_if_corrupted(out_path)
        pending_rows = select_pending_rows(all_rows, completed_keys)
        if getattr(args, "sort_by_length", True):
            pending_rows = sort_rows_by_prompt_length(pending_rows)

        skipped_count = len(all_rows) - len(pending_rows)
        total_prompts_in_splits += len(all_rows)
        total_resumed_skipped += skipped_count

        split_t0 = time.perf_counter()
        split_generated = 0
        split_new_tokens = 0

        logger.info(
            "[%s] total=%d, skipped_resumed=%d, pending=%d (dropped_corrupt=%d)",
            split,
            len(all_rows),
            skipped_count,
            len(pending_rows),
            dropped_corrupt,
        )

        with ProgressReporter(len(pending_rows), f"[{split}]") as progress:
            for out_batch, cur_batch_size in iter_batches_with_oom_retry(
                pending_rows, cur_batch_size, generate_batch,
                oom_error=torch.cuda.OutOfMemoryError,
                empty_cache=torch.cuda.empty_cache,
            ):
                append_jsonl(out_path, out_batch)
                new_tokens = sum(row["gen_tokens"] for row in out_batch)
                split_generated += len(out_batch)
                split_new_tokens += new_tokens
                progress.update(len(out_batch), tokens=new_tokens, refresh=True)

        split_wall = time.perf_counter() - split_t0
        total_generated += split_generated
        total_new_tokens += split_new_tokens
        per_split_stats[split] = {
            "total_prompts": len(all_rows),
            "resumed_skipped": skipped_count,
            "dropped_corrupt_lines": dropped_corrupt,
            "generated": split_generated,
            "final_batch_size": cur_batch_size,
            "new_tokens": split_new_tokens,
            "wall_clock_seconds": round(split_wall, 3),
            "tokens_per_second": round(split_new_tokens / split_wall, 2) if split_wall > 0 else 0.0,
        }

        wall_so_far = time.perf_counter() - gen_start
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        telemetry = _assemble_telemetry(
            args=args,
            gpu_profile=gpu_profile,
            batch_size=batch_size,
            dtype_name=dtype_name,
            peak_vram_mb=peak_vram_mb,
            model_load_time_s=model_load_s,
            adapter_load_time_s=adapter_load_s,
            total_prompts_in_splits=total_prompts_in_splits,
            total_resumed_skipped=total_resumed_skipped,
            total_generated=total_generated,
            total_new_tokens=total_new_tokens,
            wall_clock_seconds=wall_so_far,
            per_split=per_split_stats,
        )
        _write_telemetry(output_dir, telemetry)

    wall_total = time.perf_counter() - gen_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        if torch.cuda.is_available()
        else 0.0
    )
    telemetry = _assemble_telemetry(
        args=args,
        gpu_profile=gpu_profile,
        batch_size=batch_size,
        dtype_name=dtype_name,
        peak_vram_mb=peak_vram_mb,
        model_load_time_s=model_load_s,
        adapter_load_time_s=adapter_load_s,
        total_prompts_in_splits=total_prompts_in_splits,
        total_resumed_skipped=total_resumed_skipped,
        total_generated=total_generated,
        total_new_tokens=total_new_tokens,
        wall_clock_seconds=wall_total,
        per_split=per_split_stats,
    )
    _write_telemetry(output_dir, telemetry)
    return telemetry


def _run_vllm_generation(
    args: argparse.Namespace,
    splits: Sequence[str],
    maxife_dir: Path,
    output_dir: Path,
    gpu_profile: Dict[str, Any],
    batch_size: int,
    dtype_name: str,
) -> Dict[str, Any]:
    if args.adapter_path and not args.merge_adapter:
        raise ValueError(
            "Using --adapter-path with --backend vllm requires --merge-adapter "
            "so the LoRA weights are merged via merge_and_unload() before vLLM startup."
        )

    import torch  # type: ignore
    from transformers import AutoTokenizer  # type: ignore
    from vllm import LLM, SamplingParams  # type: ignore

    chunk_size = getattr(args, "vllm_chunk_size", DEFAULT_VLLM_CHUNK_SIZE)
    temp_merged_dir: Optional[Path] = None
    model_source = args.model_name
    adapter_load_s = 0.0

    try:
        if args.adapter_path:
            from peft import PeftModel  # type: ignore
            from transformers import AutoModelForCausalLM  # type: ignore

            ta0 = time.perf_counter()
            dtype_map = {
                "bfloat16": torch.bfloat16,
                "float16": torch.float16,
                "float32": torch.float32,
            }
            merge_dtype = dtype_map.get(dtype_name, torch.float16)
            base_model = AutoModelForCausalLM.from_pretrained(
                args.model_name,
                torch_dtype=merge_dtype,
                device_map="cpu",
            )
            peft_model = PeftModel.from_pretrained(base_model, args.adapter_path)
            merged = peft_model.merge_and_unload()
            temp_merged_dir = Path(tempfile.mkdtemp(prefix="maxife_merged_vllm_"))
            merged.save_pretrained(temp_merged_dir)
            tok_tmp = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=False)
            tok_tmp.save_pretrained(temp_merged_dir)
            del merged, peft_model, base_model, tok_tmp
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            adapter_load_s = time.perf_counter() - ta0
            model_source = str(temp_merged_dir)

        t0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=False)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        vllm_kwargs: Dict[str, Any] = {
            "model": model_source,
            "gpu_memory_utilization": args.vllm_gpu_memory_utilization,
            "seed": args.seed,
        }
        if args.dtype != "auto":
            vllm_kwargs["dtype"] = dtype_name
        if args.vllm_max_model_len is not None:
            vllm_kwargs["max_model_len"] = args.vllm_max_model_len

        llm = LLM(**vllm_kwargs)
        model_load_s = time.perf_counter() - t0

        sampling_params = SamplingParams(
            temperature=args.temperature,
            top_p=args.top_p if args.temperature > 0.0 else 1.0,
            max_tokens=args.max_new_tokens,
            seed=args.seed,
        )

        gen_start = time.perf_counter()
        total_prompts_in_splits = 0
        total_resumed_skipped = 0
        total_generated = 0
        total_new_tokens = 0
        per_split_stats: Dict[str, Dict[str, Any]] = {}

        for split in splits:
            input_path = get_split_input_path(maxife_dir, split)
            if not input_path.is_file():
                raise FileNotFoundError(f"Official MaXIFE split file not found: {input_path}")

            all_rows = filter_prompts(
                read_jsonl(input_path),
                prompt_filter=args.prompt_filter,
                max_samples=args.max_samples,
            )
            out_path = output_dir / f"{split}.jsonl"
            completed_keys, dropped_corrupt = repair_jsonl_if_corrupted(out_path)
            pending_rows = select_pending_rows(all_rows, completed_keys)

            skipped_count = len(all_rows) - len(pending_rows)
            total_prompts_in_splits += len(all_rows)
            total_resumed_skipped += skipped_count

            split_t0 = time.perf_counter()
            split_generated = 0
            split_new_tokens = 0

            logger.info(
                "[%s] total=%d, skipped_resumed=%d, pending=%d, chunk_size=%d",
                split, len(all_rows), skipped_count, len(pending_rows), chunk_size,
            )
            with ProgressReporter(len(pending_rows), f"[{split}]") as progress:
                for start in range(0, len(pending_rows), chunk_size):
                    batch = pending_rows[start : start + chunk_size]
                    chat_prompts = [
                        tokenizer.apply_chat_template(
                            format_chat_messages(row["prompt"], args.system_prompt),
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        for row in batch
                    ]
                    outputs = llm.generate(chat_prompts, sampling_params, use_tqdm=False)
                    if len(outputs) != len(batch):
                        raise ValueError("vLLM returned an unexpected number of responses.")
                    out_batch: List[Dict[str, Any]] = []
                    for row, req_out in zip(batch, outputs):
                        if req_out.outputs:
                            text = req_out.outputs[0].text.strip()
                            n_tok = len(req_out.outputs[0].token_ids)
                        else:
                            text = ""
                            n_tok = 0
                        out_batch.append(
                            build_output_record(
                                row,
                                text,
                                model_name=args.model_name,
                                adapter_path=args.adapter_path,
                                gen_tokens=n_tok,
                            )
                        )
                    append_jsonl(out_path, out_batch)
                    split_generated += len(out_batch)
                    new_tokens = sum(row["gen_tokens"] for row in out_batch)
                    split_new_tokens += new_tokens
                    progress.update(len(out_batch), tokens=new_tokens, refresh=True)

            split_wall = time.perf_counter() - split_t0
            total_generated += split_generated
            total_new_tokens += split_new_tokens
            per_split_stats[split] = {
                "total_prompts": len(all_rows),
                "resumed_skipped": skipped_count,
                "dropped_corrupt_lines": dropped_corrupt,
                "generated": split_generated,
                "new_tokens": split_new_tokens,
                "wall_clock_seconds": round(split_wall, 3),
                "tokens_per_second": round(split_new_tokens / split_wall, 2)
                if split_wall > 0
                else 0.0,
            }

            wall_so_far = time.perf_counter() - gen_start
            peak_vram_mb = (
                round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            telemetry = _assemble_telemetry(
                args=args,
                gpu_profile=gpu_profile,
                batch_size=chunk_size,
                dtype_name=dtype_name,
                peak_vram_mb=peak_vram_mb,
                model_load_time_s=model_load_s,
                adapter_load_time_s=adapter_load_s,
                total_prompts_in_splits=total_prompts_in_splits,
                total_resumed_skipped=total_resumed_skipped,
                total_generated=total_generated,
                total_new_tokens=total_new_tokens,
                wall_clock_seconds=wall_so_far,
                per_split=per_split_stats,
            )
            _write_telemetry(output_dir, telemetry)

        wall_total = time.perf_counter() - gen_start
        peak_vram_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
            if torch.cuda.is_available()
            else 0.0
        )
        telemetry = _assemble_telemetry(
            args=args,
            gpu_profile=gpu_profile,
            batch_size=chunk_size,
            dtype_name=dtype_name,
            peak_vram_mb=peak_vram_mb,
            model_load_time_s=model_load_s,
            adapter_load_time_s=adapter_load_s,
            total_prompts_in_splits=total_prompts_in_splits,
            total_resumed_skipped=total_resumed_skipped,
            total_generated=total_generated,
            total_new_tokens=total_new_tokens,
            wall_clock_seconds=wall_total,
            per_split=per_split_stats,
        )
        _write_telemetry(output_dir, telemetry)
        return telemetry
    finally:
        if temp_merged_dir is not None and temp_merged_dir.exists():
            shutil.rmtree(temp_merged_dir, ignore_errors=True)


def _assemble_telemetry(
    *,
    args: argparse.Namespace,
    gpu_profile: Dict[str, Any],
    batch_size: int,
    dtype_name: str,
    peak_vram_mb: float,
    model_load_time_s: float,
    adapter_load_time_s: float,
    total_prompts_in_splits: int,
    total_resumed_skipped: int,
    total_generated: int,
    total_new_tokens: int,
    wall_clock_seconds: float,
    per_split: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_name,
        "adapter_path": args.adapter_path,
        "merge_adapter": bool(args.merge_adapter),
        "backend": args.backend,
        "dtype": dtype_name,
        "use_4bit": bool(args.use_4bit),
        "batch_size": batch_size,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "seed": args.seed,
        "prompt_filter": args.prompt_filter,
        "max_samples": args.max_samples,
        "gpu_name": gpu_profile["gpu_name"],
        "vram_gb": gpu_profile["vram_gb"],
        "peak_vram_allocated_mb": peak_vram_mb,
        "peak_vram_mb": peak_vram_mb,
        "model_load_time_s": round(model_load_time_s, 3),
        "adapter_load_time_s": round(adapter_load_time_s, 3),
        "total_prompts_in_splits": total_prompts_in_splits,
        "total_prompts_resumed_skipped": total_resumed_skipped,
        "total_prompts_generated": total_generated,
        "total_new_tokens": total_new_tokens,
        "wall_clock_seconds": round(wall_clock_seconds, 3),
        "tokens_per_second": (
            round(total_new_tokens / wall_clock_seconds, 2) if wall_clock_seconds > 0 else 0.0
        ),
        "per_split": per_split,
    }


def run_generation(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute generation across all resolved MaXIFE splits."""
    set_global_seed(args.seed)
    maxife_dir = ensure_maxife_repo(args.maxife_dir, auto_clone=args.auto_clone)
    output_dir = ensure_dir(args.output_dir)
    gpu_profile = detect_gpu_profile()

    batch_size = (
        int(args.batch_size)
        if args.batch_size is not None
        else int(gpu_profile["recommended_gen_batch_size"])
    )
    dtype_name = _resolve_dtype_name(args.dtype, gpu_profile)
    splits = getattr(args, "resolved_languages", None) or _expand_language_args(args.languages)

    logger.info(
        "Starting generation: model=%s backend=%s gpu=%s (%.1f GB) dtype=%s batch=%d splits=%d",
        args.model_name,
        args.backend,
        gpu_profile["gpu_name"],
        gpu_profile["vram_gb"],
        dtype_name,
        getattr(args, "vllm_chunk_size", DEFAULT_VLLM_CHUNK_SIZE) if args.backend == "vllm" else batch_size,
        len(splits),
    )

    if args.backend == "vllm":
        return _run_vllm_generation(
            args, splits, maxife_dir, output_dir, gpu_profile, batch_size, dtype_name
        )
    return _run_hf_generation(
        args, splits, maxife_dir, output_dir, gpu_profile, batch_size, dtype_name
    )


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    )
    args = parse_args(argv)
    return run_generation(args)


if __name__ == "__main__":
    main()
