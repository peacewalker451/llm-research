"""TRL-free LoRA / QLoRA SFT trainer for budgeted MaXIFE experiments.

Built directly on ``transformers.Trainer``, ``peft``, and the assistant-only
dataset/collator in ``maxife_lab.data_pool``. Heavy ML libraries (``torch``,
``transformers``, ``peft``, ``bitsandbytes``) are imported lazily inside
training execution so CLI parsing, checkpoint discovery, and compatibility
utilities work cleanly on minimal CPU hosts.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from maxife_lab.config import (
    detect_gpu_profile,
    ensure_dir,
    read_jsonl,
    set_global_seed,
)

CHECKPOINT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")


def filter_kwargs_for_callable(
    fn: Callable[..., Any],
    kwargs: Mapping[str, Any],
    aliases: Optional[Mapping[str, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Filter and alias kwargs against ``fn``'s signature for version compatibility.

    Handles cross-version ``transformers`` differences cleanly, such as:
    - ``eval_strategy`` vs legacy ``evaluation_strategy`` in ``TrainingArguments``
    - ``processing_class`` vs legacy ``tokenizer`` in ``Trainer``
    - ``dtype`` vs legacy ``torch_dtype`` in ``from_pretrained``

    Args:
        fn: Target callable or class (e.g. ``TrainingArguments``, ``Trainer``).
        kwargs: Desired keyword arguments using canonical names.
        aliases: Optional mapping ``canonical_name -> (fallback_name_1, ...)``.

    Returns:
        Filtered dictionary safe to pass as ``**result`` to ``fn``.
    """
    alias_map = aliases or {}
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return dict(kwargs)

    params = sig.parameters
    explicit_names = {
        name
        for name, param in params.items()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }
    has_var_keyword = any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )

    filtered: Dict[str, Any] = {}
    for key, value in kwargs.items():
        if key in explicit_names:
            filtered[key] = value
            continue

        matched_alias: Optional[str] = None
        for candidate in alias_map.get(key, ()):
            if candidate in explicit_names:
                matched_alias = candidate
                break

        if matched_alias is not None:
            if matched_alias not in filtered:
                filtered[matched_alias] = value
            continue

        if has_var_keyword:
            filtered[key] = value

    return filtered


def resolve_from_pretrained_dtype_kwarg(
    model_cls: Any,
    dtype_value: Any,
) -> Dict[str, Any]:
    """Pick ``dtype`` or ``torch_dtype`` depending on transformers signature."""
    if dtype_value is None:
        return {}
    try:
        sig = inspect.signature(model_cls.from_pretrained)
        if "dtype" in sig.parameters:
            return {"dtype": dtype_value}
        if "torch_dtype" in sig.parameters:
            return {"torch_dtype": dtype_value}
    except (TypeError, ValueError, AttributeError):
        pass
    return {"torch_dtype": dtype_value}


def parse_target_modules(spec: str) -> Union[str, List[str]]:
    """Parse ``--target-modules`` into either ``'all-linear'`` or a list of module names."""
    cleaned = (spec or "all-linear").strip()
    if cleaned.lower() == "all-linear":
        return "all-linear"
    modules = [item.strip() for item in cleaned.split(",") if item.strip()]
    if not modules:
        return "all-linear"
    return modules


def find_latest_checkpoint(output_dir: Union[str, Path]) -> Optional[str]:
    """Return the path to the highest-step ``checkpoint-*`` directory, if any."""
    root = Path(output_dir)
    if not root.is_dir():
        return None
    best_step = -1
    best_path: Optional[Path] = None
    for child in root.iterdir():
        if not child.is_dir():
            continue
        match = CHECKPOINT_DIR_RE.match(child.name)
        if match:
            step = int(match.group(1))
            if step > best_step:
                best_step = step
                best_path = child
    return str(best_path) if best_path is not None else None


def resolve_resume_checkpoint(
    resume_arg: Optional[str],
    output_dir: Union[str, Path],
) -> Optional[str]:
    """Interpret ``--resume-from-checkpoint`` ('auto', 'none', or explicit path)."""
    if not resume_arg:
        return None
    normalized = resume_arg.strip()
    if not normalized or normalized.lower() in {"none", "false", "no", "off"}:
        return None
    if normalized.lower() == "auto":
        return find_latest_checkpoint(output_dir)
    ckpt_path = Path(normalized)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Requested checkpoint does not exist: {ckpt_path}")
    return str(ckpt_path)


def load_selected_records(
    pool_file: Union[str, Path],
    indices_file: Optional[Union[str, Path]] = None,
    max_samples: int = 0,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load candidate pool records and optionally subset them via ``selected_indices.json``."""
    pool = read_jsonl(pool_file)
    if not pool:
        raise ValueError(f"Candidate pool is empty: {pool_file}")

    selection_meta: Dict[str, Any] = {
        "method": "full_pool",
        "ablation": None,
        "budget_fraction": 1.0,
        "budget_tokens": None,
        "actual_selected_tokens": None,
        "selection_seconds": 0.0,
        "pool_size": len(pool),
    }

    if indices_file:
        with open(indices_file, "r", encoding="utf-8") as fp:
            sel = json.load(fp)

        selected: List[Dict[str, Any]] = []
        if "selected_indices" in sel and sel["selected_indices"] is not None:
            for idx in sel["selected_indices"]:
                int_idx = int(idx)
                if int_idx < 0 or int_idx >= len(pool):
                    raise IndexError(
                        f"Selected index {int_idx} out of range for pool size {len(pool)}"
                    )
                selected.append(pool[int_idx])
        elif "selected_ids" in sel and sel["selected_ids"] is not None:
            id_to_row: Dict[str, Dict[str, Any]] = {}
            for row in pool:
                rec_id = row.get("id", row.get("sample_id"))
                if rec_id is not None:
                    id_to_row[str(rec_id)] = row
            for sid in sel["selected_ids"]:
                key = str(sid)
                if key not in id_to_row:
                    raise KeyError(f"Selected sample id '{key}' not found in {pool_file}")
                selected.append(id_to_row[key])
        else:
            raise ValueError(
                f"Selection file {indices_file} must contain 'selected_indices' or 'selected_ids'."
            )

        raw_ablation = sel.get("ablation")
        norm_ablation = None if raw_ablation in (None, "", "none") else str(raw_ablation)
        selection_meta.update(
            {
                "method": sel.get("method", "selected"),
                "ablation": norm_ablation,
                "budget_fraction": sel.get(
                    "budget_fraction",
                    round(len(selected) / max(len(pool), 1), 6),
                ),
                "budget_tokens": sel.get("budget_tokens"),
                "actual_selected_tokens": sel.get("actual_selected_tokens"),
                "selection_seconds": float(sel.get("selection_seconds", 0.0) or 0.0),
                "indices_file": str(indices_file),
            }
        )
        return selected, selection_meta

    if max_samples and 0 < max_samples < len(pool):
        rng = random.Random(seed)
        chosen_indices = sorted(rng.sample(range(len(pool)), max_samples))
        selected = [pool[i] for i in chosen_indices]
        selection_meta.update(
            {
                "method": "random_cap",
                "budget_fraction": round(len(selected) / len(pool), 6),
            }
        )
        return selected, selection_meta

    return pool, selection_meta


def stratified_train_val_split(
    records: Sequence[Dict[str, Any]],
    val_ratio: float = 0.05,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Deterministic language-stratified train/validation split."""
    n = len(records)
    if val_ratio <= 0.0 or n < 2:
        return list(records), []

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in records:
        lang = str(row.get("language") or row.get("lang") or "unknown")
        groups[lang].append(row)

    rng = random.Random(seed)
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []

    for lang in sorted(groups.keys()):
        bucket = list(groups[lang])
        rng.shuffle(bucket)
        k = int(round(len(bucket) * val_ratio))
        if k == 0 and len(bucket) >= max(4, int(math.ceil(1.0 / max(val_ratio, 1e-6)))):
            k = 1
        k = min(k, max(0, len(bucket) - 1))
        val_rows.extend(bucket[:k])
        train_rows.extend(bucket[k:])

    if not val_rows and len(train_rows) >= 2:
        rng.shuffle(train_rows)
        val_rows.append(train_rows.pop())

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    return train_rows, val_rows


def resolve_training_hyperparams(
    args: argparse.Namespace,
    gpu_profile: Mapping[str, Any],
) -> Dict[str, Any]:
    """Resolve auto batch size, grad accumulation, and dtype from hardware profile."""
    cuda_ok = bool(gpu_profile.get("cuda_available", False))
    rec_bs = int(gpu_profile.get("recommended_train_batch_size", 1))
    rec_ga = int(gpu_profile.get("recommended_grad_accum", 16))
    rec_dtype = str(gpu_profile.get("recommended_dtype", "float32"))

    batch_size = args.batch_size if args.batch_size > 0 else rec_bs
    grad_accum = args.grad_accum if args.grad_accum > 0 else rec_ga

    if args.dtype == "auto":
        resolved_dtype = rec_dtype if cuda_ok else "float32"
    else:
        resolved_dtype = args.dtype
        if not cuda_ok and resolved_dtype == "float16":
            resolved_dtype = "float32"

    use_4bit = bool(args.use_4bit)
    if use_4bit and not cuda_ok:
        use_4bit = False

    return {
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "dtype": resolved_dtype,
        "use_4bit": use_4bit,
        "bf16": cuda_ok and resolved_dtype == "bfloat16",
        "fp16": cuda_ok and resolved_dtype == "float16",
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for LoRA / QLoRA SFT training."""
    parser = argparse.ArgumentParser(
        description="TRL-free LoRA / QLoRA SFT trainer for budgeted MaXIFE experiments."
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="Qwen/Qwen2.5-3B-Instruct",
        help="Hugging Face base model ID or local path.",
    )
    parser.add_argument(
        "--pool-file",
        type=str,
        required=True,
        help="Path to candidate_pool.jsonl.",
    )
    parser.add_argument(
        "--indices-file",
        type=str,
        default=None,
        help="Optional path to selected_indices.json. If omitted, uses full pool or --max-samples.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Optional sample cap when --indices-file is omitted (0 means full pool).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory for checkpoints, final_adapter/, and train_metrics.json.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.05,
        help="Deterministic language-stratified holdout validation ratio.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=1536,
        help="Maximum sequence length for assistant-only SFT.",
    )
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank r.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha scaling.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout.")
    parser.add_argument(
        "--target-modules",
        type=str,
        default="all-linear",
        help="LoRA target modules ('all-linear' or comma-separated module names).",
    )
    parser.add_argument("--epochs", type=float, default=2.0, help="Number of training epochs.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Optional step cap for strict step-matched experiments (-1 disables).",
    )
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate.")
    parser.add_argument("--warmup-ratio", type=float, default=0.05, help="Warmup ratio.")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=0,
        help="Per-device train batch size (0 = auto from detect_gpu_profile()).",
    )
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=0,
        help="Gradient accumulation steps (0 = auto from detect_gpu_profile()).",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["auto", "bfloat16", "float16"],
        default="auto",
        help="Computation precision ('auto', 'bfloat16', or 'float16').",
    )
    parser.add_argument(
        "--use-4bit",
        action="store_true",
        help="Enable 4-bit NF4 QLoRA (recommended for T4 16GB or 7B models on L4 24GB).",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable gradient checkpointing to reduce peak VRAM (default: True).",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default="auto",
        help="'auto' to resume from latest checkpoint-* in output_dir, 'none' to disable, or explicit path.",
    )
    parser.add_argument("--save-steps", type=int, default=100, help="Checkpoint save interval in steps.")
    parser.add_argument("--logging-steps", type=int, default=10, help="Logging interval in steps.")
    parser.add_argument("--save-total-limit", type=int, default=2, help="Maximum checkpoints retained on disk.")
    parser.add_argument(
        "--method",
        type=str,
        default=None,
        help="Optional override for method label saved in train_metrics.json.",
    )
    parser.add_argument(
        "--budget-fraction",
        type=float,
        default=None,
        help="Optional override for budget_fraction saved in train_metrics.json.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser


def _count_dataset_tokens(dataset: Any) -> Tuple[int, int]:
    """Compute (total_prompt_and_response_tokens, total_supervised_assistant_tokens)."""
    total_tokens = 0
    supervised_tokens = 0
    for idx in range(len(dataset)):
        item = dataset[idx]
        input_ids = item["input_ids"]
        labels = item["labels"]
        total_tokens += len(input_ids)
        supervised_tokens += sum(1 for tok in labels if int(tok) != -100)
    return total_tokens, supervised_tokens


def _extract_final_train_loss(train_result: Any, log_history: Sequence[Mapping[str, Any]]) -> Optional[float]:
    """Extract a clean scalar final training loss from Trainer output."""
    if getattr(train_result, "training_loss", None) is not None:
        val = float(train_result.training_loss)
        if not math.isnan(val):
            return val
    for entry in reversed(log_history):
        if "loss" in entry and entry["loss"] is not None:
            return float(entry["loss"])
        if "train_loss" in entry and entry["train_loss"] is not None:
            return float(entry["train_loss"])
    return None


def _build_collator(collator_cls: Any, tokenizer: Any) -> Any:
    """Instantiate AssistantOnlyDataCollator robustly across minor signature variants."""
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    candidates = {
        "tokenizer": tokenizer,
        "pad_token_id": int(pad_id),
    }
    kwargs = filter_kwargs_for_callable(collator_cls, candidates)
    return collator_cls(**kwargs)


def train_lora(args: argparse.Namespace) -> Dict[str, Any]:
    """Run LoRA / QLoRA SFT training and persist final adapter + rich telemetry."""
    # Lazy imports keep CLI/config utilities runnable on CPU hosts without PyTorch.
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainingArguments,
    )

    from maxife_lab.data_pool import AssistantOnlyDataCollator, AssistantOnlySFTDataset

    set_global_seed(args.seed)
    output_dir = ensure_dir(args.output_dir)
    final_adapter_dir = ensure_dir(output_dir / "final_adapter")

    gpu_profile = detect_gpu_profile()
    hp = resolve_training_hyperparams(args, gpu_profile)

    selected_records, selection_meta = load_selected_records(
        pool_file=args.pool_file,
        indices_file=args.indices_file,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    train_records, val_records = stratified_train_val_split(
        selected_records,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    train_dataset = AssistantOnlySFTDataset(
        train_records,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )
    val_dataset = (
        AssistantOnlySFTDataset(
            val_records,
            tokenizer=tokenizer,
            max_length=args.max_length,
        )
        if val_records
        else None
    )

    total_tokens, supervised_tokens = _count_dataset_tokens(train_dataset)

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[hp["dtype"]]

    model_kwargs: Dict[str, Any] = {}
    if hp["use_4bit"]:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_dtype,
        )
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs.update(
            resolve_from_pretrained_dtype_kwarg(AutoModelForCausalLM, torch_dtype)
        )
        if torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    model.config.use_cache = False

    if hp["use_4bit"]:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(args.gradient_checkpointing),
        )
    elif args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    target_modules = parse_target_modules(args.target_modules)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_ratio = trainable_params / max(total_params, 1)

    eval_strategy = "epoch" if val_dataset is not None else "no"
    save_strategy = "steps" if args.save_steps > 0 else "epoch"

    raw_train_args: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": float(args.epochs),
        "max_steps": int(args.max_steps),
        "per_device_train_batch_size": hp["batch_size"],
        "per_device_eval_batch_size": hp["batch_size"],
        "gradient_accumulation_steps": hp["grad_accum"],
        "learning_rate": float(args.lr),
        "warmup_ratio": float(args.warmup_ratio),
        "weight_decay": float(args.weight_decay),
        "lr_scheduler_type": "cosine",
        "bf16": hp["bf16"],
        "fp16": hp["fp16"],
        "optim": "paged_adamw_8bit" if hp["use_4bit"] else "adamw_torch",
        "gradient_checkpointing": bool(args.gradient_checkpointing),
        "logging_steps": int(args.logging_steps),
        "save_strategy": save_strategy,
        "save_steps": int(args.save_steps),
        "save_total_limit": int(args.save_total_limit),
        "eval_strategy": eval_strategy,
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": int(args.seed),
        "data_seed": int(args.seed),
        "dataloader_pin_memory": torch.cuda.is_available(),
    }
    if args.gradient_checkpointing:
        raw_train_args["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    training_args = TrainingArguments(
        **filter_kwargs_for_callable(
            TrainingArguments,
            raw_train_args,
            aliases={"eval_strategy": ("evaluation_strategy",)},
        )
    )

    collator = _build_collator(AssistantOnlyDataCollator, tokenizer)
    trainer_kwargs = filter_kwargs_for_callable(
        Trainer,
        {
            "model": model,
            "args": training_args,
            "train_dataset": train_dataset,
            "eval_dataset": val_dataset,
            "data_collator": collator,
            "processing_class": tokenizer,
        },
        aliases={"processing_class": ("tokenizer",)},
    )
    trainer = Trainer(**trainer_kwargs)

    resume_ckpt = resolve_resume_checkpoint(args.resume_from_checkpoint, output_dir)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_ckpt)
    eval_metrics: Dict[str, Any] = {}
    if val_dataset is not None:
        eval_metrics = trainer.evaluate()
    wall_clock_seconds = round(time.perf_counter() - t0, 3)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        if torch.cuda.is_available()
        else 0.0
    )

    model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    method_label = args.method or selection_meta.get("method") or "full_pool"
    budget_fraction = (
        float(args.budget_fraction)
        if args.budget_fraction is not None
        else float(selection_meta.get("budget_fraction", 1.0))
    )

    metrics: Dict[str, Any] = {
        "model_name": args.model_name,
        "method": method_label,
        "ablation": selection_meta.get("ablation"),
        "budget_fraction": budget_fraction,
        "seed": int(args.seed),
        "gpu_name": gpu_profile.get("gpu_name", "CPU"),
        "vram_gb": float(gpu_profile.get("vram_gb", 0.0)),
        "dtype": hp["dtype"],
        "use_4bit": hp["use_4bit"],
        "trainable_params": int(trainable_params),
        "total_params": int(total_params),
        "trainable_ratio": round(trainable_ratio, 6),
        "num_train_samples": len(train_dataset),
        "num_val_samples": len(val_dataset) if val_dataset is not None else 0,
        "total_prompt_and_response_tokens": int(total_tokens),
        "total_supervised_assistant_tokens": int(supervised_tokens),
        "wall_clock_seconds": wall_clock_seconds,
        "peak_vram_mb": peak_vram_mb,
        "final_train_loss": _extract_final_train_loss(
            train_result,
            getattr(trainer.state, "log_history", []),
        ),
        "final_val_loss": (
            float(eval_metrics["eval_loss"])
            if "eval_loss" in eval_metrics and eval_metrics["eval_loss"] is not None
            else None
        ),
        "effective_batch_size": hp["effective_batch_size"],
        "epochs": float(args.epochs),
        "max_steps": int(args.max_steps),
        "lora_r": int(args.lora_r),
        "lora_alpha": int(args.lora_alpha),
        "lora_dropout": float(args.lora_dropout),
        "target_modules": target_modules,
        "lr": float(args.lr),
        "max_length": int(args.max_length),
        "resumed_from_checkpoint": resume_ckpt,
        "final_adapter_dir": str(final_adapter_dir),
        "selection_metadata": selection_meta,
    }

    metrics_path = output_dir / "train_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2)

    return metrics


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    metrics = train_lora(args)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
