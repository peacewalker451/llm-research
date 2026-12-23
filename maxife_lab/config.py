"""Shared configuration, language taxonomy, and I/O helpers for maxife_lab.

All constants here are verified against OPPO-Mente-Lab/MaXIFE (ACL 2025) and
CohereLabs/aya_dataset. Keep this module pure Python stdlib so it imports
cleanly both on minimal local environments and on Google Colab Pro+.
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class LanguageSpec:
    """Metadata aligning a MaXIFE language file with Aya ISO-639-3 codes."""

    name: str                  # MaXIFE filename stem, e.g. "japanese"
    maxife_code: str           # MaXIFE JSONL "language" field, e.g. "jp"
    aya_code: Optional[str]    # CohereLabs/aya_dataset "language_code", or None if unseen
    resource_tier: str         # "high" | "mid" | "low"
    script: str                # Primary script family


# Verified against third_party/MaXIFE/data/input/*.jsonl (23 monolingual languages)
# and CohereLabs/aya_dataset language_code statistics (19 seen, 4 zero-shot unseen).
MAXIFE_LANGUAGES: Dict[str, LanguageSpec] = {
    # High-resource (10 languages)
    "english": LanguageSpec("english", "en", "eng", "high", "Latin"),
    "chinese": LanguageSpec("chinese", "zh", "zho", "high", "CJK"),
    "japanese": LanguageSpec("japanese", "jp", "jpn", "high", "CJK"),
    "french": LanguageSpec("french", "fr", "fra", "high", "Latin"),
    "italian": LanguageSpec("italian", "it", "ita", "high", "Latin"),
    "portuguese": LanguageSpec("portuguese", "pt", "por", "high", "Latin"),
    "korean": LanguageSpec("korean", "ko", "kor", "high", "Hangul"),
    "indonesian": LanguageSpec("indonesian", "id", "ind", "high", "Latin"),
    "turkish": LanguageSpec("turkish", "tr", "tur", "high", "Latin"),
    "swedish": LanguageSpec("swedish", "sv", "swe", "high", "Latin"),
    # Mid-resource (7 languages)
    "romanian": LanguageSpec("romanian", "ro", None, "mid", "Latin"),
    "hindi": LanguageSpec("hindi", "hi", "hin", "mid", "Devanagari"),
    "bengali": LanguageSpec("bengali", "bn", "ben", "mid", "Bengali"),
    "malay": LanguageSpec("malay", "ms", "zsm", "mid", "Latin"),
    "filipino": LanguageSpec("filipino", "tl", "fil", "mid", "Latin"),
    "tamil": LanguageSpec("tamil", "ta", "tam", "mid", "Tamil"),
    "telugu": LanguageSpec("telugu", "te", "tel", "mid", "Telugu"),
    # Low-resource (6 languages)
    "zulu": LanguageSpec("zulu", "zu", "zul", "low", "Latin"),
    "malagasy": LanguageSpec("malagasy", "mg", "plt", "low", "Latin"),
    "kyrgyz": LanguageSpec("kyrgyz", "ky", "kir", "low", "Cyrillic"),
    "armenian": LanguageSpec("armenian", "hy", None, "low", "Armenian"),
    "georgian": LanguageSpec("georgian", "ka", None, "low", "Georgian"),
    "quechua": LanguageSpec("quechua", "qu", None, "low", "Latin"),
}

ALL_MONOLINGUAL_LANGUAGES: Tuple[str, ...] = tuple(sorted(MAXIFE_LANGUAGES.keys()))
ALL_CROSS_LINGUAL_SPLITS: Tuple[str, ...] = tuple(
    f"english_to_{lang}" for lang in ALL_MONOLINGUAL_LANGUAGES if lang != "english"
)

AYA_CODE_TO_MAXIFE_LANG: Dict[str, str] = {
    spec.aya_code: spec.name
    for spec in MAXIFE_LANGUAGES.values()
    if spec.aya_code is not None
}

MAXIFE_CODE_TO_LANG: Dict[str, str] = {
    spec.maxife_code: spec.name for spec in MAXIFE_LANGUAGES.values()
}

SEEN_IN_AYA_LANGUAGES: Tuple[str, ...] = tuple(
    sorted(name for name, spec in MAXIFE_LANGUAGES.items() if spec.aya_code is not None)
)
UNSEEN_TRANSFER_LANGUAGES: Tuple[str, ...] = tuple(
    sorted(name for name, spec in MAXIFE_LANGUAGES.items() if spec.aya_code is None)
)

# Curated preset suites for fast Colab Pro+ iteration vs full ACL paper tables
LANGUAGE_PRESETS: Dict[str, Tuple[str, ...]] = {
    # Fast 6-language MVP covering High (en/zh/jp), Mid (hi), Low (zu/mg) + 5 scripts
    "mvp6": ("english", "chinese", "japanese", "hindi", "zulu", "malagasy"),
    # 8-language suite adding 2 strictly zero-shot unseen low-resource languages (hy, qu)
    "mvp8": ("english", "chinese", "japanese", "hindi", "zulu", "malagasy", "armenian", "quechua"),
    # 6 cross-lingual pairs matching mvp6 (non-English) + korean
    "cross6": (
        "english_to_chinese",
        "english_to_japanese",
        "english_to_hindi",
        "english_to_zulu",
        "english_to_malagasy",
        "english_to_quechua",
    ),
    "all_mono": ALL_MONOLINGUAL_LANGUAGES,
    "all_cross": ALL_CROSS_LINGUAL_SPLITS,
    "all": ALL_MONOLINGUAL_LANGUAGES + ALL_CROSS_LINGUAL_SPLITS,
}

RULE_CATEGORIES: Tuple[str, ...] = (
    "keywords",
    "length",
    "format",
    "repeat",
    "marks",
    "citation",
    "emoji",
)
MODEL_CATEGORIES: Tuple[str, ...] = (
    "style",
    "tone",
    "content",
    "language_switch",
)
ALL_11_CATEGORIES: Tuple[str, ...] = RULE_CATEGORIES + MODEL_CATEGORIES
MODEL_PREFIXES: Tuple[str, ...] = tuple(f"{c}:" for c in MODEL_CATEGORIES)


class ProgressReporter:
    """Stream progress to stdout, with a dependency-free fallback for CLI runs."""

    def __init__(self, total: int, desc: str, unit: str = "prompts") -> None:
        self.total = total
        self.desc = desc
        self.unit = unit
        self.done = 0
        self.tokens = 0
        try:
            from tqdm import tqdm  # type: ignore
        except ImportError:
            self._bar = None
        else:
            self._bar = tqdm(
                total=total, desc=f"{desc} 0/{total}", unit=unit, mininterval=1.0,
                dynamic_ncols=False, file=sys.stdout, disable=False,
                bar_format="{desc} |{bar:12}|",
            )
        self._start = self._last_print = time.perf_counter()

    def update(self, count: int = 1, *, tokens: Optional[int] = None, refresh: bool = False) -> None:
        """Count completed items. Force a refresh after expensive batches."""
        self.done += count
        self.tokens += tokens or 0
        now = time.perf_counter()
        if self._bar is None and not refresh and self.done < self.total and now - self._last_print < 1.0:
            return
        elapsed = max(now - self._start, 1e-6)
        rate = self.done / elapsed
        remaining = round((self.total - self.done) / rate) if rate else 0
        minutes, seconds = divmod(remaining, 60)
        token_rate = f" | {self.tokens / elapsed:.1f} tok/s" if tokens is not None else ""
        status = (
            f"{self.desc} {self.done}/{self.total} | {rate:.2f} {self.unit}/s{token_rate}"
            f" | ETA {minutes:02d}:{seconds:02d}"
        )
        if self._bar is not None:
            self._bar.set_description_str(status, refresh=False)
            if not self._bar.update(count) and refresh:
                self._bar.refresh()
        else:
            print(status, flush=True)
            self._last_print = now

    def __enter__(self) -> ProgressReporter:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._bar is not None:
            self._bar.close()


def resolve_language_list(languages: Sequence[str]) -> List[str]:
    """Expand preset names (e.g., 'mvp6', 'all_mono') into canonical MaXIFE split names."""
    resolved: List[str] = []
    seen = set()
    for item in languages:
        key = item.strip().lower()
        if not key:
            continue
        if key in LANGUAGE_PRESETS:
            candidates = list(LANGUAGE_PRESETS[key])
        elif key in MAXIFE_LANGUAGES:
            candidates = [key]
        elif key.startswith("english_to_") and key[len("english_to_"):] in MAXIFE_LANGUAGES:
            target = key[len("english_to_"):]
            if target == "english":
                raise ValueError("Invalid cross-lingual split: english_to_english")
            candidates = [key]
        elif key in MAXIFE_CODE_TO_LANG:
            candidates = [MAXIFE_CODE_TO_LANG[key]]
        else:
            valid = sorted(list(LANGUAGE_PRESETS.keys()) + list(MAXIFE_LANGUAGES.keys()))
            raise ValueError(f"Unknown language or preset '{item}'. Valid options include: {valid[:15]}...")
        for c in candidates:
            if c not in seen:
                seen.add(c)
                resolved.append(c)
    return resolved


def split_base_language(split_name: str) -> str:
    """Return canonical target language name for both monolingual and english_to_* splits."""
    if split_name.startswith("english_to_"):
        return split_name[len("english_to_"):]
    return split_name


def is_cross_lingual_split(split_name: str) -> bool:
    return split_name.startswith("english_to_")


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, 1):
            text = line.strip()
            if not text:
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    p = Path(path)
    ensure_dir(p.parent)
    count = 0
    with open(p, "w", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def append_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> int:
    p = Path(path)
    ensure_dir(p.parent)
    count = 0
    with open(p, "a", encoding="utf-8") as fp:
        for row in rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
        fp.flush()
    return count


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across stdlib, NumPy, and PyTorch when installed."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np  # type: ignore

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch  # type: ignore

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text_for_dedup(text: str) -> str:
    """Normalize text for exact/near-duplicate leakage checks across languages."""
    text = unicodedata.normalize("NFKC", text or "").lower().strip()
    return _WHITESPACE_RE.sub(" ", text)


def detect_gpu_profile() -> Dict[str, Any]:
    """Inspect current hardware and recommend Colab Pro+ precision/batch defaults."""
    profile: Dict[str, Any] = {
        "cuda_available": False,
        "gpu_name": "CPU",
        "vram_gb": 0.0,
        "bf16_supported": False,
        "recommended_dtype": "float32",
        "recommended_use_4bit": False,
        "recommended_gen_batch_size": 4,
        "recommended_feature_batch_size": 2,
        "recommended_train_batch_size": 1,
        "recommended_grad_accum": 16,
    }
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            return profile
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024 ** 3), 2)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        name = props.name
        profile.update(
            {
                "cuda_available": True,
                "gpu_name": name,
                "vram_gb": vram_gb,
                "bf16_supported": bf16_ok,
                "recommended_dtype": "bfloat16" if bf16_ok else "float16",
            }
        )
        if vram_gb >= 38.0:  # A100 40GB / 80GB / H100
            profile.update(
                {
                    "recommended_use_4bit": False,
                    "recommended_gen_batch_size": 64,
                    "recommended_feature_batch_size": 16,
                    "recommended_train_batch_size": 4,
                    "recommended_grad_accum": 8,
                }
            )
        elif vram_gb >= 20.0:  # L4 24GB / A10G / RTX 3090/4090
            profile.update(
                {
                    "recommended_use_4bit": False,
                    "recommended_gen_batch_size": 32,
                    "recommended_feature_batch_size": 8,
                    "recommended_train_batch_size": 2,
                    "recommended_grad_accum": 16,
                }
            )
        else:  # T4 15-16GB
            profile.update(
                {
                    "recommended_use_4bit": True,
                    "recommended_gen_batch_size": 8,
                    "recommended_feature_batch_size": 4,
                    "recommended_train_batch_size": 1,
                    "recommended_grad_accum": 32,
                }
            )
    except ImportError:
        pass
    return profile
