"""One-pass frozen base-model feature & uncertainty extractor for Colab Pro+.

For each candidate in candidate_pool.jsonl, computes under the frozen base model
in a single causal forward pass (torch.no_grad()):
  1. last_hidden: L2-normalized mean-pooled last-layer hidden state over prompt
     tokens (float16, optionally reduced via deterministic random projection or PCA).
  2. mid_hidden: optional (--save-mid-layer, default layer L//2) L2-normalized
     mean-pooled mid-layer hidden state over prompt tokens (float16).
  3. response_nll: exact mean negative log-likelihood over assistant response tokens
     (using the same assistant-only masking as SFT training).
  4. response_entropy: exact mean token-level predictive Shannon entropy over
     assistant response tokens.
  5. token_length: exact total tokenized sequence length (int32) for strict token-
     budget matching in selectors.py.

Supports crash-proof chunked checkpointing every --checkpoint-every samples and
automatic resume on Colab Pro+ (A100 / L4 / T4).

Lazy-imports torch, numpy, and transformers inside runtime functions so CLI parsing
and pure-Python planning helpers remain importable without GPU dependencies.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from maxife_lab.config import (
    ProgressReporter,
    detect_gpu_profile,
    ensure_dir,
    read_jsonl,
    set_global_seed,
    write_jsonl,
)
from maxife_lab.data_pool import build_assistant_only_example


def plan_chunks(total_items: int, chunk_size: int) -> List[Tuple[int, int]]:
    """Partition [0, total_items) into half-open (start, end) checkpoint ranges."""
    if total_items < 0:
        raise ValueError(f"total_items must be >= 0, got {total_items}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    return [(s, min(s + chunk_size, total_items)) for s in range(0, total_items, chunk_size)]


def chunk_paths(checkpoint_dir: Path, start: int, end: int) -> Tuple[Path, Path]:
    stem = f"chunk_{start:07d}_{end:07d}"
    return checkpoint_dir / f"{stem}.npz", checkpoint_dir / f"{stem}.meta.jsonl"


def _atomic_save_npz(path: Path, arrays: Dict[str, Any]) -> None:
    import numpy as np  # type: ignore

    ensure_dir(path.parent)
    tmp_path = path.with_suffix(".tmp.npz")
    with open(tmp_path, "wb") as fp:
        np.savez(fp, **arrays)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp_path, path)


def _atomic_write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    tmp_path = path.with_suffix(".tmp.jsonl")
    write_jsonl(tmp_path, rows)
    os.replace(tmp_path, path)


def make_random_projection_matrix(in_dim: int, out_dim: int, seed: int) -> Any:
    """Create deterministic scaled Gaussian Johnson-Lindenstrauss projection [in_dim, out_dim]."""
    import numpy as np  # type: ignore

    rng = np.random.default_rng(seed)
    mat = rng.normal(loc=0.0, scale=1.0 / math.sqrt(out_dim), size=(in_dim, out_dim))
    return mat.astype(np.float32)


def _l2_normalize_np(arr: Any, eps: float = 1e-8) -> Any:
    import numpy as np  # type: ignore

    arr32 = arr.astype(np.float32, copy=False)
    norms = np.linalg.norm(arr32, axis=-1, keepdims=True)
    return arr32 / np.maximum(norms, eps)


def apply_pca_reduction(arr: Any, valid_mask: Any, proj_dim: int) -> Any:
    """Fit top-proj_dim PCA on valid rows and return L2-normalized float16 projections."""
    import numpy as np  # type: ignore

    n, d = arr.shape
    if proj_dim <= 0 or proj_dim >= d:
        return _l2_normalize_np(arr).astype(np.float16)

    valid_idx = np.flatnonzero(valid_mask)
    if len(valid_idx) < 2:
        return _l2_normalize_np(arr[:, :proj_dim]).astype(np.float16)

    x_valid = arr[valid_idx].astype(np.float32)
    mean = x_valid.mean(axis=0, keepdims=True)
    centered = x_valid - mean
    # Use covariance eigendecomposition when d <= N_valid, else thin SVD
    if d <= len(valid_idx):
        cov = (centered.T @ centered) / max(1, len(valid_idx) - 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1][:proj_dim]
        basis = eigvecs[:, order].astype(np.float32)
    else:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        basis = vt[:proj_dim].T.astype(np.float32)

    all_proj = (arr.astype(np.float32) - mean) @ basis
    all_proj = _l2_normalize_np(all_proj)
    all_proj[~valid_mask] = 0.0
    return all_proj.astype(np.float16)


def _resolve_dtype(dtype_name: str, gpu_profile: Dict[str, Any]) -> Any:
    import torch  # type: ignore

    name = dtype_name.lower()
    if name == "auto":
        name = gpu_profile["recommended_dtype"]
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Choose from auto, bfloat16, float16, float32.")
    return mapping[name], name


def _load_frozen_model_and_tokenizer(
    model_name: str,
    dtype_name: str,
    use_4bit: Optional[bool],
    gpu_profile: Dict[str, Any],
) -> Tuple[Any, Any, str, bool]:
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    torch_dtype, resolved_dtype_name = _resolve_dtype(dtype_name, gpu_profile)
    resolved_4bit = gpu_profile["recommended_use_4bit"] if use_4bit is None else bool(use_4bit)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = (
                tokenizer.eos_token_id[0]
                if isinstance(tokenizer.eos_token_id, (list, tuple))
                else tokenizer.eos_token_id
            )
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    model_kwargs: Dict[str, Any] = {
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
    }
    if gpu_profile["cuda_available"]:
        model_kwargs["device_map"] = "auto"
        if resolved_4bit:
            from transformers import BitsAndBytesConfig  # type: ignore

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            try:
                sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
                dtype_key = "dtype" if "dtype" in sig.parameters else "torch_dtype"
            except (TypeError, ValueError):
                dtype_key = "torch_dtype"
            model_kwargs[dtype_key] = torch_dtype
    else:
        resolved_4bit = False
        try:
            sig = inspect.signature(AutoModelForCausalLM.from_pretrained)
            dtype_key = "dtype" if "dtype" in sig.parameters else "torch_dtype"
        except (TypeError, ValueError):
            dtype_key = "torch_dtype"
        model_kwargs[dtype_key] = torch.float32
        resolved_dtype_name = "float32"

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer, resolved_dtype_name, resolved_4bit


def _pool_prompt_hidden(hidden: Any, prompt_mask: Any) -> Any:
    """Mean-pool hidden states [B, T, H] over boolean prompt_mask [B, T] in float32."""
    import torch  # type: ignore

    mask_f = prompt_mask.unsqueeze(-1).to(dtype=torch.float32)
    denom = mask_f.sum(dim=1).clamp(min=1.0)
    pooled = (hidden.to(dtype=torch.float32) * mask_f).sum(dim=1) / denom
    norms = torch.linalg.vector_norm(pooled, dim=-1, keepdim=True).clamp(min=1e-8)
    return pooled / norms


def _infer_model_input_device(model: Any) -> Any:
    import torch  # type: ignore

    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight"):
            return emb.weight.device
    except Exception:
        pass
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _extract_chunk(
    chunk_records: Sequence[Dict[str, Any]],
    chunk_start: int,
    model: Any,
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    save_mid_layer: bool,
    mid_layer_idx: Optional[int],
    proj_matrix: Optional[Any],
    mid_proj_matrix: Optional[Any],
    hidden_size: int,
    out_dim: int,
    progress: Optional[ProgressReporter] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Optional[int]]:
    import numpy as np  # type: ignore
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    n = len(chunk_records)
    last_hidden_out = np.zeros((n, out_dim), dtype=np.float16)
    mid_hidden_out = np.zeros((n, out_dim), dtype=np.float16) if save_mid_layer else None
    response_nll_out = np.full((n,), np.nan, dtype=np.float32)
    response_entropy_out = np.full((n,), np.nan, dtype=np.float32)
    token_length_out = np.zeros((n,), dtype=np.int32)
    prompt_tokens_out = np.zeros((n,), dtype=np.int32)
    response_tokens_out = np.zeros((n,), dtype=np.int32)
    valid_mask_out = np.zeros((n,), dtype=np.bool_)

    # Tokenize chunk using the exact assistant-only SFT masking routine
    tokenized_items: List[Tuple[int, Dict[str, List[int]]]] = []
    for local_idx, rec in enumerate(chunk_records):
        messages = rec.get("messages") or [
            {"role": "user", "content": rec.get("prompt", "")},
            {"role": "assistant", "content": rec.get("response", "")},
        ]
        ex = build_assistant_only_example(messages, tokenizer, max_length=max_length)
        if ex is None:
            token_length_out[local_idx] = int(rec.get("est_tokens", 0))
            continue
        tokenized_items.append((local_idx, ex))

    if progress is not None and len(tokenized_items) < n:
        progress.update(n - len(tokenized_items))

    # Sort valid items in chunk by length to minimize padding waste in forward passes
    tokenized_items.sort(key=lambda pair: len(pair[1]["input_ids"]))

    device = _infer_model_input_device(model)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    resolved_mid_idx = mid_layer_idx

    with torch.no_grad():
        for b_start in range(0, len(tokenized_items), batch_size):
            batch = tokenized_items[b_start : b_start + batch_size]
            max_seq = max(len(ex["input_ids"]) for _, ex in batch)

            input_ids_rows: List[List[int]] = []
            attn_rows: List[List[int]] = []
            label_rows: List[List[int]] = []
            for _, ex in batch:
                seq_len = len(ex["input_ids"])
                pad_len = max_seq - seq_len
                input_ids_rows.append(ex["input_ids"] + [pad_id] * pad_len)
                attn_rows.append(ex["attention_mask"] + [0] * pad_len)
                label_rows.append(ex["labels"] + [-100] * pad_len)

            input_ids = torch.tensor(input_ids_rows, dtype=torch.long, device=device)
            attention_mask = torch.tensor(attn_rows, dtype=torch.long, device=device)
            labels = torch.tensor(label_rows, dtype=torch.long, device=device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )

            hidden_states = outputs.hidden_states
            last_layer = hidden_states[-1]
            prompt_mask = (attention_mask == 1) & (labels == -100)
            pooled_last = _pool_prompt_hidden(last_layer, prompt_mask).cpu().numpy()

            if proj_matrix is not None:
                pooled_last = _l2_normalize_np(pooled_last @ proj_matrix)
            pooled_last_f16 = pooled_last.astype(np.float16)

            pooled_mid_f16 = None
            if save_mid_layer:
                num_states = len(hidden_states)  # embedding + L transformer layers
                if resolved_mid_idx is None:
                    resolved_mid_idx = max(1, (num_states - 1) // 2)
                clamped_mid = max(0, min(resolved_mid_idx, num_states - 1))
                pooled_mid = _pool_prompt_hidden(hidden_states[clamped_mid], prompt_mask).cpu().numpy()
                if mid_proj_matrix is not None:
                    pooled_mid = _l2_normalize_np(pooled_mid @ mid_proj_matrix)
                pooled_mid_f16 = pooled_mid.astype(np.float16)

            # Per-example response NLL & Shannon entropy over ONLY response tokens
            # (crucial VRAM optimization for large-vocab models like Qwen2.5 152k vocab)
            logits = outputs.logits
            shift_logits = logits[:, :-1, :]
            shift_labels = labels[:, 1:]

            for b_i, (local_idx, ex) in enumerate(batch):
                resp_positions = (shift_labels[b_i] != -100).nonzero(as_tuple=True)[0]
                n_total = len(ex["input_ids"])
                n_prompt = sum(1 for lbl in ex["labels"] if lbl == -100)
                n_resp = int(resp_positions.numel())

                token_length_out[local_idx] = n_total
                prompt_tokens_out[local_idx] = n_prompt
                response_tokens_out[local_idx] = n_resp
                last_hidden_out[local_idx] = pooled_last_f16[b_i]
                if mid_hidden_out is not None and pooled_mid_f16 is not None:
                    mid_hidden_out[local_idx] = pooled_mid_f16[b_i]

                if n_resp > 0:
                    item_logits = shift_logits[b_i, resp_positions, :].to(dtype=torch.float32)
                    item_targets = shift_labels[b_i, resp_positions]
                    log_probs = F.log_softmax(item_logits, dim=-1)
                    token_nll = -log_probs.gather(-1, item_targets.unsqueeze(-1)).squeeze(-1)
                    probs = log_probs.exp()
                    token_ent = -(probs * log_probs).sum(dim=-1).clamp(min=0.0)
                    response_nll_out[local_idx] = float(token_nll.mean().item())
                    response_entropy_out[local_idx] = float(token_ent.mean().item())
                    valid_mask_out[local_idx] = True

            del outputs, hidden_states, logits, shift_logits
            if progress is not None:
                progress.update(len(batch), refresh=True)

    arrays: Dict[str, Any] = {
        "last_hidden": last_hidden_out,
        "response_nll": response_nll_out,
        "response_entropy": response_entropy_out,
        "token_length": token_length_out,
        "prompt_tokens": prompt_tokens_out,
        "response_tokens": response_tokens_out,
        "valid_mask": valid_mask_out,
    }
    if mid_hidden_out is not None:
        arrays["mid_hidden"] = mid_hidden_out

    meta_rows: List[Dict[str, Any]] = []
    for local_idx, rec in enumerate(chunk_records):
        valid = bool(valid_mask_out[local_idx])
        meta_rows.append(
            {
                "pool_index": chunk_start + local_idx,
                "id": rec.get("id", f"row_{chunk_start + local_idx}"),
                "language": rec.get("language", "unknown"),
                "resource_tier": rec.get("resource_tier", "unknown"),
                "constraint_group": rec.get("constraint_group", "general"),
                "valid": valid,
                "token_length": int(token_length_out[local_idx]),
                "prompt_tokens": int(prompt_tokens_out[local_idx]),
                "response_tokens": int(response_tokens_out[local_idx]),
                "response_nll": None if not valid else round(float(response_nll_out[local_idx]), 6),
                "response_entropy": None if not valid else round(float(response_entropy_out[local_idx]), 6),
            }
        )

    return arrays, meta_rows, resolved_mid_idx


def merge_feature_chunks(
    checkpoint_dir: Path,
    chunks: Sequence[Tuple[int, int]],
    output_dir: Path,
    proj_method: str = "random",
    proj_dim: int = 128,
    save_mid_layer: bool = False,
) -> Tuple[Path, Path, int, int]:
    """Merge per-chunk checkpoint files into features.npz and feature_meta.jsonl."""
    import numpy as np  # type: ignore

    arrays_by_key: Dict[str, List[Any]] = {
        "last_hidden": [],
        "response_nll": [],
        "response_entropy": [],
        "token_length": [],
        "prompt_tokens": [],
        "response_tokens": [],
        "valid_mask": [],
    }
    if save_mid_layer:
        arrays_by_key["mid_hidden"] = []

    all_meta: List[Dict[str, Any]] = []
    for start, end in chunks:
        npz_path, meta_path = chunk_paths(checkpoint_dir, start, end)
        with np.load(npz_path) as data:
            for key in list(arrays_by_key.keys()):
                if key in data:
                    arrays_by_key[key].append(data[key])
        all_meta.extend(read_jsonl(meta_path))

    merged: Dict[str, Any] = {}
    for key, parts in arrays_by_key.items():
        if parts:
            merged[key] = np.concatenate(parts, axis=0)

    if proj_method == "pca" and proj_dim > 0 and "last_hidden" in merged:
        valid_mask = merged["valid_mask"]
        merged["last_hidden"] = apply_pca_reduction(merged["last_hidden"], valid_mask, proj_dim)
        if "mid_hidden" in merged:
            merged["mid_hidden"] = apply_pca_reduction(merged["mid_hidden"], valid_mask, proj_dim)

    features_path = output_dir / "features.npz"
    meta_path = output_dir / "feature_meta.jsonl"
    _atomic_save_npz(features_path, merged)
    _atomic_write_jsonl(meta_path, all_meta)

    n_total = len(all_meta)
    n_valid = int(merged["valid_mask"].sum()) if "valid_mask" in merged else 0
    return features_path, meta_path, n_total, n_valid


def extract_features(
    pool_path: str | Path,
    model_name: str,
    output_dir: str | Path,
    max_length: int = 1536,
    batch_size: Optional[int] = None,
    proj_dim: int = 128,
    proj_method: str = "random",
    save_mid_layer: bool = False,
    mid_layer_idx: Optional[int] = None,
    checkpoint_every: int = 512,
    dtype: str = "auto",
    use_4bit: Optional[bool] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run crash-proof one-pass feature extraction and write merged artifacts."""
    import torch  # type: ignore

    t0 = time.perf_counter()
    set_global_seed(seed)
    out_dir = ensure_dir(output_dir)
    ckpt_dir = ensure_dir(out_dir / "checkpoints")

    records = read_jsonl(pool_path)
    if not records:
        raise ValueError(f"Candidate pool is empty: {pool_path}")

    gpu_profile = detect_gpu_profile()
    # Full-sequence logits and hidden states need more memory than autoregressive decoding.
    resolved_batch_size = batch_size if batch_size is not None else gpu_profile["recommended_feature_batch_size"]

    chunks = plan_chunks(len(records), checkpoint_every)
    pending_chunks: List[Tuple[int, int]] = []
    resumed_chunks = 0
    for start, end in chunks:
        npz_path, meta_path = chunk_paths(ckpt_dir, start, end)
        if npz_path.exists() and meta_path.exists():
            resumed_chunks += 1
        else:
            pending_chunks.append((start, end))

    resolved_dtype_name = dtype
    resolved_4bit = bool(use_4bit) if use_4bit is not None else gpu_profile["recommended_use_4bit"]
    resolved_mid_idx = mid_layer_idx
    hidden_size: Optional[int] = None
    peak_vram_mb = 0.0

    if pending_chunks:
        model, tokenizer, resolved_dtype_name, resolved_4bit = _load_frozen_model_and_tokenizer(
            model_name=model_name,
            dtype_name=dtype,
            use_4bit=use_4bit,
            gpu_profile=gpu_profile,
        )
        hidden_size = int(getattr(model.config, "hidden_size", 0))
        if hidden_size <= 0:
            raise ValueError("Unable to infer model.config.hidden_size for feature extraction.")

        use_stream_proj = proj_method == "random" and proj_dim > 0 and proj_dim < hidden_size
        out_dim = proj_dim if use_stream_proj else hidden_size
        proj_matrix = make_random_projection_matrix(hidden_size, proj_dim, seed=seed) if use_stream_proj else None
        mid_proj_matrix = (
            make_random_projection_matrix(hidden_size, proj_dim, seed=seed + 1009)
            if (use_stream_proj and save_mid_layer)
            else None
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        pending_count = sum(end - start for start, end in pending_chunks)
        with ProgressReporter(pending_count, "[features]", "samples") as progress:
            for start, end in pending_chunks:
                arrays, meta_rows, resolved_mid_idx = _extract_chunk(
                    chunk_records=records[start:end],
                    chunk_start=start,
                    model=model,
                    tokenizer=tokenizer,
                    max_length=max_length,
                    batch_size=resolved_batch_size,
                    save_mid_layer=save_mid_layer,
                    mid_layer_idx=resolved_mid_idx,
                    proj_matrix=proj_matrix,
                    mid_proj_matrix=mid_proj_matrix,
                    hidden_size=hidden_size,
                    out_dim=out_dim,
                    progress=progress,
                )
                npz_path, meta_path = chunk_paths(ckpt_dir, start, end)
                _atomic_save_npz(npz_path, arrays)
                _atomic_write_jsonl(meta_path, meta_rows)

        if torch.cuda.is_available():
            peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)

    features_path, meta_path, n_total, n_valid = merge_feature_chunks(
        checkpoint_dir=ckpt_dir,
        chunks=chunks,
        output_dir=out_dir,
        proj_method=proj_method,
        proj_dim=proj_dim,
        save_mid_layer=save_mid_layer,
    )

    elapsed = max(1e-6, time.perf_counter() - t0)
    telemetry: Dict[str, Any] = {
        "model_name": model_name,
        "pool_path": str(pool_path),
        "features_path": str(features_path),
        "feature_meta_path": str(meta_path),
        "gpu_name": gpu_profile["gpu_name"],
        "vram_gb": gpu_profile["vram_gb"],
        "peak_vram_mb": peak_vram_mb,
        "wall_clock_seconds": round(elapsed, 3),
        "samples_total": n_total,
        "samples_valid": n_valid,
        "samples_skipped": n_total - n_valid,
        "samples_per_sec": round(n_total / elapsed, 2),
        "hidden_size": hidden_size,
        "proj_dim": proj_dim,
        "proj_method": proj_method,
        "save_mid_layer": save_mid_layer,
        "mid_layer_idx": resolved_mid_idx,
        "max_length": max_length,
        "batch_size": resolved_batch_size,
        "checkpoint_every": checkpoint_every,
        "resumed_chunks": resumed_chunks,
        "total_chunks": len(chunks),
        "dtype": resolved_dtype_name,
        "use_4bit": resolved_4bit,
        "seed": seed,
    }
    telemetry_path = out_dir / "prep_telemetry.json"
    telemetry_path.write_text(json.dumps(telemetry, indent=2, ensure_ascii=False), encoding="utf-8")
    return telemetry


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Extract frozen base-model hidden states, response NLL, and token entropy."
    )
    ap.add_argument("--pool", type=str, required=True, help="Path to candidate_pool.jsonl.")
    ap.add_argument("--model-name", type=str, required=True, help="Frozen base Hugging Face model ID.")
    ap.add_argument("--output-dir", type=str, required=True, help="Output directory for features.npz & telemetry.")
    ap.add_argument("--max-length", type=int, default=1536, help="Maximum sequence length for masking & extraction.")
    ap.add_argument("--batch-size", type=int, default=None, help="Forward batch size (auto-selected by GPU if omitted).")
    ap.add_argument("--proj-dim", type=int, default=128, help="Target projection dimension (0 disables reduction).")
    ap.add_argument(
        "--proj-method",
        type=str,
        choices=["random", "pca", "none"],
        default="random",
        help="Hidden-state dimensionality reduction strategy.",
    )
    ap.add_argument(
        "--save-mid-layer",
        action="store_true",
        help="Also save mean-pooled mid-layer hidden states (layer L//2) for constraint-calibration research.",
    )
    ap.add_argument("--mid-layer-idx", type=int, default=None, help="Optional explicit hidden_states index for mid layer.")
    ap.add_argument("--checkpoint-every", type=int, default=512, help="Checkpoint chunk size in samples.")
    ap.add_argument("--dtype", type=str, default="auto", choices=["auto", "bfloat16", "float16", "float32"])
    ap.add_argument("--use-4bit", action="store_true", default=None, help="Force 4-bit NF4 loading.")
    ap.add_argument("--no-4bit", dest="use_4bit", action="store_false", help="Disable 4-bit loading even on 16GB GPUs.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed for random projection.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    telemetry = extract_features(
        pool_path=args.pool,
        model_name=args.model_name,
        output_dir=args.output_dir,
        max_length=args.max_length,
        batch_size=args.batch_size,
        proj_dim=args.proj_dim,
        proj_method=args.proj_method,
        save_mid_layer=args.save_mid_layer,
        mid_layer_idx=args.mid_layer_idx,
        checkpoint_every=args.checkpoint_every,
        dtype=args.dtype,
        use_4bit=args.use_4bit,
        seed=args.seed,
    )
    print(json.dumps(telemetry, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
