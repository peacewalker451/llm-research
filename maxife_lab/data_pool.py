"""Leakage-free multilingual + constraint-aware SFT candidate pool builder.

Builds a standardized SFT candidate pool from ungated Hugging Face datasets:
  1. CohereLabs/aya_dataset (19 of MaXIFE's 23 languages; intentionally leaves
     armenian, georgian, quechua, romanian as strict zero-shot unseen tests)
  2. allenai/tulu-3-sft-personas-instruction-following (verifiable English constraints)
  3. Optional argilla/ifeval-like-data (config="filtered")

Also provides:
  - LeakageFilter: exact + char 20-gram / word 8-gram Jaccard anti-leakage index
    against MaXIFE's 23 monolingual + 22 cross-lingual benchmark prompt files.
  - detect_constraint_tags / assign_constraint_group: explicit + multilingual regex
    constraint taxonomy tagger.
  - build_assistant_only_example / AssistantOnlySFTDataset / AssistantOnlyDataCollator:
    battle-tested assistant-only SFT masking with zero TRL dependency and lazy torch import.

All core logic runs in pure Python stdlib without numpy, torch, or transformers.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import unicodedata
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from maxife_lab.config import (
    ALL_CROSS_LINGUAL_SPLITS,
    ALL_MONOLINGUAL_LANGUAGES,
    AYA_CODE_TO_MAXIFE_LANG,
    MAXIFE_LANGUAGES,
    ensure_dir,
    normalize_text_for_dedup,
    read_jsonl,
    set_global_seed,
    write_jsonl,
)

# Canonical constraint taxonomy aligned with MaXIFE (ACL 2025) & IFEval.
# Ordered from highest specificity (rarest / most structural) to general.
CONSTRAINT_PRIORITY: Tuple[str, ...] = (
    "citation",
    "emoji",
    "repeat",
    "language_switch",
    "marks",
    "keywords",
    "length",
    "format",
    "style_tone",
    "general",
)

CANONICAL_CONSTRAINT_TAGS: Set[str] = set(CONSTRAINT_PRIORITY)

# Mapping of explicit IFEval / Tulu-3 / Argilla / MaXIFE constraint prefixes & keys.
_EXPLICIT_PREFIX_MAP: Dict[str, str] = {
    "keywords": "keywords",
    "keyword": "keywords",
    "length_constraints": "length",
    "length": "length",
    "detectable_format": "format",
    "detectable_content": "format",
    "format": "format",
    "punctuation": "marks",
    "change_case": "marks",
    "marks": "marks",
    "repeat": "repeat",
    "citation": "citation",
    "emoji": "emoji",
    "language": "language_switch",
    "language_switch": "language_switch",
    "style": "style_tone",
    "tone": "style_tone",
    "style_tone": "style_tone",
    "content": "style_tone",
}

_EXPLICIT_EXACT_MAP: Dict[str, str] = {
    "startend:quotation": "marks",
    "startend:end_checker": "format",
    "combination:repeat_prompt": "repeat",
    "combination:two_responses": "format",
    "language:response_language": "language_switch",
    "punctuation:no_comma": "marks",
    "detectable_format:json_format": "format",
    "detectable_format:number_bullet_lists": "format",
    "detectable_format:title": "format",
    "detectable_format:multiple_sections": "format",
    "detectable_format:number_highlighted_sections": "format",
    "detectable_format:constrained_response": "format",
    "detectable_content:number_placeholders": "format",
    "detectable_content:postscript": "format",
}

# Multilingual regex patterns (English, Chinese, Japanese, general structural cues).
_CONSTRAINT_REGEXES: Dict[str, Tuple[re.Pattern[str], ...]] = {
    "format": (
        re.compile(r"\b(?:json|yaml|xml|csv|markdown|html\s+table|markdown\s+table)\b", re.IGNORECASE),
        re.compile(r"\b(?:ordered\s+list|numbered\s+list|bullet(?:ed)?\s+list|bullet\s+points?)\b", re.IGNORECASE),
        re.compile(r"\b(?:#-?marked\s+title|section\s+headers?|multiple\s+sections?|two\s+different\s+(?:responses?|answers?))\b", re.IGNORECASE),
        re.compile(r"\b(?:postscript|p\.s\.|highlighted\s+sections?|double\s+angular\s+brackets|<<[^>]+>>)\b", re.IGNORECASE),
        re.compile(r"(?:json\s*格式|markdown\s*格式|有序列表|无序列表|项目符号|编号列表|带有?\s*#\s*标记的?标题|两个不同的回答|表格形式|用表格)"),
        re.compile(r"(?:json\s*形式|markdown\s*形式|番号付きリスト|箇条書き|#\s*記号.*タイトル|二つの異なる回答|2つの異なる回答|表形式)"),
    ),
    "length": (
        re.compile(
            r"\b(?:at\s+least|at\s+most|no\s+more\s+than|less\s+than|fewer\s+than|more\s+than|between|exactly|under|over|minimum(?:\s+of)?|maximum(?:\s+of)?)\s+\d+(?:\s*(?:to|-|and)\s*\d+)?\s+(?:words?|sentences?|paragraphs?|characters?|chars?|lines?|items?|bullets?)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(?:word\s+count|character\s+count|sentence\s+count|paragraph\s+count)\b", re.IGNORECASE),
        re.compile(r"\b\d+\s*(?:to|-)\s*\d+\s+(?:words?|sentences?|paragraphs?|characters?)\b", re.IGNORECASE),
        re.compile(r"(?:字数|词数|字符数|句子数量|段落数).{0,16}(?:\d+|不少于|不超过|至少|最少|最多|之间|以内)"),
        re.compile(r"(?:至少|最少|最多|不超过|不少于|正好|大约|必须分)\s*\d+\s*(?:个字|字|个词|词|句|句话|段|段落|个字符|字符|行)"),
        re.compile(r"(?:文字数|単語数|段落数).{0,16}(?:\d+|以上|以下|以内|の間|未満)"),
        re.compile(r"(?:少なくとも|最低|最大|ちょうど)?\s*\d+\s*(?:字|文字|単語|文|段落)(?:以上|以下|以内|から|の間|未満)"),
    ),
    "keywords": (
        re.compile(
            r"\b(?:appear|occur|used?|include|contain)\s+(?:at\s+least|at\s+most|exactly|no\s+more\s+than)?\s*\d+\s+times?\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:must|should|do\s+not|don't|never|avoid)\s+(?:include|contain|use|mention)\s+(?:the\s+)?(?:word|words|phrase|keyword|keywords|letter)\b",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:must|should)\s+appear\s+in\s+(?:the\s+)?(?:first|last)\s+sentence\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(?:forbidden\s+words?|banned\s+words?|first\s+word\s+of\s+your\s+response|last\s+word\s+of\s+your\s+response|key\s*words?\s*:\s*)\b", re.IGNORECASE),
        re.compile(r"(?:词语|关键词|单词|字眼|短语).{0,24}(?:出现|包含|不得|不要|必须|不能|禁止|\d+\s*次)"),
        re.compile(r"(?:出现|包含).{0,12}(?:至少|最少|最多|正好|恰好)\s*\d+\s*次"),
        re.compile(r"(?:第一个词语?|首个词|最后一个词).{0,10}(?:必须是|应为|为)"),
        re.compile(r"(?:言葉|語句|単語|キーワード).{0,24}(?:出現|含め|使用しない|禁止|最初|最後|\d+\s*回)"),
    ),
    "marks": (
        re.compile(r"\b(?:no\s+commas?|without\s+(?:using\s+)?(?:any\s+)?commas?|avoid\s+(?:using\s+)?(?:any\s+)?commas?)\b", re.IGNORECASE),
        re.compile(r"\b(?:enclose|wrap|surround)\s+(?:your\s+)?(?:entire\s+)?(?:response|answer|output)\s+in\s+(?:double\s+)?quotes?\b", re.IGNORECASE),
        re.compile(r"\b(?:double\s+quotes?|quotation\s+marks?|all\s+caps|all\s+uppercase|all\s+lowercase|capital\s+letters?|exclamation\s+marks?|replace\s+all\s+commas?)\b", re.IGNORECASE),
        re.compile(r"(?:双引号|引号|逗号|感叹号|问号|标点符号|全大写|全小写).{0,16}(?:包裹|避免|不要|替换|转换|不能|禁止|使用)"),
        re.compile(r"(?:避免使用|不要使用|不得使用|禁用).{0,8}(?:任何)?(?:逗号|标点|引号|句号)"),
        re.compile(r"(?:二重引用符|引用符|カンマ|読点|句点|感嘆符|大文字|小文字).{0,18}(?:囲|使用しない|変換|避け|禁止)"),
    ),
    "repeat": (
        re.compile(r"\b(?:repeat\s+the\s+(?:request|prompt|question|instruction)|first\s+sentence.{0,64}(?:same|identical).{0,48}last\s+sentence)\b", re.IGNORECASE),
        re.compile(r"(?:重复(?:上面|以下|我的)?(?:提示|问题|请求|指令)|第一句话?.{0,32}最后一句.{0,20}完全?相同)"),
        re.compile(r"(?:最初の文.{0,32}最後の文.{0,20}(?:完全に)?同じ|プロンプトを繰り返|質問を繰り返)"),
    ),
    "citation": (
        re.compile(r"\b(?:citation|citations|cite|references?)\b.{0,30}(?:\[x\]|\[\d+\]|brackets?|format|sources?|inline)", re.IGNORECASE),
        re.compile(r"\bquoted\s+content\s+must\s+be\s+in\s+\[x\]\s+format\b", re.IGNORECASE),
        re.compile(r"(?:引用.{0,20}(?:\[x\]|\[\d+\]|方括号|格式|出处|来源)|引用内容.{0,12}形式)"),
    ),
    "emoji": (
        re.compile(r"\bemojis?\b", re.IGNORECASE),
        re.compile(r"(?:表情符号|绘文字|絵文字)"),
    ),
    "language_switch": (
        re.compile(
            r"\b(?:respond|reply|answer|write|provide\s+your\s+response|translate\s+and\s+answer)\s+(?:entirely\s+|only\s+)?in\s+(?:english|chinese|mandarin|japanese|french|italian|portuguese|korean|indonesian|turkish|swedish|romanian|hindi|bengali|malay|filipino|tagalog|tamil|telugu|zulu|malagasy|kyrgyz|armenian|georgian|quechua|spanish|german|arabic|russian)\b",
            re.IGNORECASE,
        ),
        re.compile(r"(?:请用|必须用|只能用|使用|用)(?:中文|汉语|英文|英语|日语|日文|法语|韩语|德语|西班牙语|印地语|阿拉伯语|俄语)(?:回答|回复|撰写|作答|输出)"),
        re.compile(r"(?:日本語|英語|中国語|韓国語|フランス語|スペイン語|ドイツ語)で(?:回答|答え|書|返信)"),
    ),
    "style_tone": (
        re.compile(
            r"\b(?:formal|informal|casual|humorous|sarcastic|polite|empathetic|academic|professional|poetic|friendly|enthusiastic|persuasive|conversational|concise|dramatic)\s+(?:tone|style|voice|manner)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(?:in\s+the\s+style\s+of|maintain\s+a\s+\w+\s+tone|(?:tone|style)\s+(?:should|must)\s+be)\b", re.IGNORECASE),
        re.compile(r"(?:语气|风格|口吻).{0,12}(?:正式|幽默|学术|礼貌|轻松|专业|友好|诗意|严肃|热情|简洁)"),
        re.compile(r"(?:口調|文体|トーン|スタイル).{0,12}(?:フォーマル|丁寧|カジュアル|ユーモア|学術|専門的|親しみ)"),
    ),
}


def _parse_explicit_constraints(explicit_constraints: Any) -> List[str]:
    """Normalize explicit constraint metadata from list, tuple, JSON string, or scalar."""
    if explicit_constraints is None:
        return []
    if isinstance(explicit_constraints, str):
        text = explicit_constraints.strip()
        if not text:
            return []
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass
        return [text]
    if isinstance(explicit_constraints, (list, tuple, set)):
        out: List[str] = []
        for item in explicit_constraints:
            if item is None:
                continue
            if isinstance(item, dict):
                for key in ("instruction_id", "type", "name", "constraint", "description"):
                    val = item.get(key)
                    if val:
                        out.append(str(val).strip())
            else:
                s = str(item).strip()
                if s:
                    out.append(s)
        return out
    return [str(explicit_constraints).strip()]


def detect_constraint_tags(
    prompt: str,
    explicit_constraints: Optional[Any] = None,
) -> List[str]:
    """Detect canonical MaXIFE constraint tags from explicit labels and multilingual regexes.

    Returns a deterministic list of tags ordered by CONSTRAINT_PRIORITY, or ["general"]
    if no specific constraint is detected.
    """
    matched: Set[str] = set()

    # 1. Explicit constraint labels (Tulu-3 / Argilla / MaXIFE)
    for raw_label in _parse_explicit_constraints(explicit_constraints):
        norm_label = raw_label.strip().lower()
        if not norm_label:
            continue
        if norm_label in _EXPLICIT_EXACT_MAP:
            matched.add(_EXPLICIT_EXACT_MAP[norm_label])
            continue
        if ":" in norm_label:
            prefix, suffix = norm_label.split(":", 1)
            prefix = prefix.strip()
            suffix = suffix.strip()
            if prefix in _EXPLICIT_PREFIX_MAP:
                matched.add(_EXPLICIT_PREFIX_MAP[prefix])
            elif "repeat" in suffix:
                matched.add("repeat")
            elif "quote" in suffix or "comma" in suffix or "case" in suffix or "capital" in suffix:
                matched.add("marks")
            elif "word" in suffix or "sentence" in suffix or "paragraph" in suffix:
                matched.add("length")
            elif "language" in suffix:
                matched.add("language_switch")
            elif "emoji" in suffix:
                matched.add("emoji")
            elif "cit" in suffix or "bracket" in suffix:
                matched.add("citation")
            else:
                matched.add("format")
            continue
        if norm_label in CANONICAL_CONSTRAINT_TAGS and norm_label != "general":
            matched.add(norm_label)
            continue
        # Fallback: natural-language explicit constraint text (e.g., Tulu-3 descriptions)
        for tag, patterns in _CONSTRAINT_REGEXES.items():
            if any(pat.search(raw_label) for pat in patterns):
                matched.add(tag)

    # 2. Multilingual regex heuristics on the prompt itself
    text = prompt or ""
    if text:
        for tag, patterns in _CONSTRAINT_REGEXES.items():
            if tag in matched:
                continue
            if any(pat.search(text) for pat in patterns):
                matched.add(tag)

    if not matched:
        return ["general"]

    return [tag for tag in CONSTRAINT_PRIORITY if tag in matched]


def assign_constraint_group(constraint_tags: Sequence[str]) -> str:
    """Return the most specific non-general canonical tag, or 'general'."""
    tag_set = set(constraint_tags or ())
    for tag in CONSTRAINT_PRIORITY:
        if tag != "general" and tag in tag_set:
            return tag
    return "general"


# ---------------------------------------------------------------------------
# Strict Anti-Leakage Filter (Exact + Exact Prefix-Filtered N-Gram Jaccard)
# ---------------------------------------------------------------------------

def _char_ngrams(norm_text: str, n: int) -> Set[str]:
    if not norm_text:
        return set()
    if len(norm_text) < n:
        return set()
    return {norm_text[i : i + n] for i in range(len(norm_text) - n + 1)}


def _word_ngrams(norm_text: str, n: int) -> Set[str]:
    if not norm_text:
        return set()
    words = norm_text.split(" ")
    if len(words) < n:
        return set()
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def _gram_hash(gram: str) -> int:
    return zlib.crc32(gram.encode("utf-8")) & 0xFFFFFFFF


def _prefix_hashes(grams: Set[str], threshold: float) -> List[int]:
    """Compute exact prefix-filtering signature hashes guaranteeing zero false negatives.

    For any two sets A, B with Jaccard(A, B) >= threshold:
      |A cap B| >= ceil(threshold * max(|A|, |B|)) >= ceil(threshold * |A|)
    So sorting A by a universal deterministic key (crc32(g), g) and keeping the first
    |A| - ceil(threshold * |A|) + 1 elements guarantees P(A) cap P(B) != empty.
    """
    m = len(grams)
    if m == 0:
        return []
    min_overlap = math.ceil(threshold * m)
    prefix_len = max(1, m - min_overlap + 1)
    # Sort by hash only; hash collisions only increase candidate recall, never drop matches.
    hashes = sorted(_gram_hash(g) for g in grams)
    return hashes[:prefix_len]


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    inter = sum(1 for x in a if x in b)
    if inter == 0:
        return 0.0
    union = len(a) + len(b) - inter
    return inter / union if union > 0 else 0.0


class LeakageFilter:
    """Strict exact + char 20-gram + word 8-gram Jaccard anti-leakage index.

    Uses exact prefix filtering on both char n-grams and word n-grams so that every
    candidate with Jaccard >= jaccard_threshold against ANY reference MaXIFE prompt
    is guaranteed to be caught, while keeping build time & memory fast in pure Python.
    """

    def __init__(
        self,
        reference_prompts: Iterable[str],
        jaccard_threshold: float = 0.65,
        char_ngram_n: int = 20,
        word_ngram_n: int = 8,
    ) -> None:
        if not (0.0 < jaccard_threshold <= 1.0):
            raise ValueError(f"jaccard_threshold must be in (0, 1], got {jaccard_threshold}")
        self.jaccard_threshold = float(jaccard_threshold)
        self.char_ngram_n = int(char_ngram_n)
        self.word_ngram_n = int(word_ngram_n)

        self._exact_set: Set[str] = set()
        self._ref_texts: List[str] = []
        self._ref_char_lens: List[int] = []
        self._ref_word_lens: List[int] = []
        self._char_index: Dict[int, List[int]] = defaultdict(list)
        self._word_index: Dict[int, List[int]] = defaultdict(list)
        self._char_gram_cache: Dict[int, Set[str]] = {}
        self._word_gram_cache: Dict[int, Set[str]] = {}

        for raw in reference_prompts:
            norm = normalize_text_for_dedup(raw)
            if not norm or norm in self._exact_set:
                continue
            self._exact_set.add(norm)
            doc_id = len(self._ref_texts)
            self._ref_texts.append(norm)

            c_grams = _char_ngrams(norm, self.char_ngram_n)
            self._ref_char_lens.append(len(c_grams))
            if c_grams:
                for h in set(_prefix_hashes(c_grams, self.jaccard_threshold)):
                    self._char_index[h].append(doc_id)

            w_grams = _word_ngrams(norm, self.word_ngram_n)
            self._ref_word_lens.append(len(w_grams))
            if w_grams:
                for h in set(_prefix_hashes(w_grams, self.jaccard_threshold)):
                    self._word_index[h].append(doc_id)

    @property
    def num_references(self) -> int:
        return len(self._ref_texts)

    @classmethod
    def from_jsonl_files(
        cls,
        paths: Sequence[str | Path],
        jaccard_threshold: float = 0.65,
        char_ngram_n: int = 20,
        word_ngram_n: int = 8,
    ) -> "LeakageFilter":
        prompts: List[str] = []
        for path in paths:
            p = Path(path)
            if not p.exists():
                continue
            for row in read_jsonl(p):
                prompt = row.get("prompt") or row.get("instruction") or ""
                if prompt:
                    prompts.append(str(prompt))
        return cls(
            prompts,
            jaccard_threshold=jaccard_threshold,
            char_ngram_n=char_ngram_n,
            word_ngram_n=word_ngram_n,
        )

    @classmethod
    def from_maxife_dir(
        cls,
        maxife_dir: str | Path,
        jaccard_threshold: float = 0.65,
        char_ngram_n: int = 20,
        word_ngram_n: int = 8,
        split_names: Optional[Sequence[str]] = None,
    ) -> "LeakageFilter":
        base = Path(maxife_dir)
        input_dir = base / "data" / "input"
        if not input_dir.exists():
            # Allow caller to pass data/input directly
            if base.exists() and any(base.glob("*.jsonl")):
                input_dir = base
            else:
                raise FileNotFoundError(f"MaXIFE input directory not found: {input_dir}")

        if split_names is None:
            official = ALL_MONOLINGUAL_LANGUAGES + ALL_CROSS_LINGUAL_SPLITS
            paths = [input_dir / f"{name}.jsonl" for name in official if (input_dir / f"{name}.jsonl").exists()]
            if not paths:
                paths = sorted(input_dir.glob("*.jsonl"))
        else:
            paths = [input_dir / f"{name}.jsonl" for name in split_names]

        return cls.from_jsonl_files(
            paths,
            jaccard_threshold=jaccard_threshold,
            char_ngram_n=char_ngram_n,
            word_ngram_n=word_ngram_n,
        )

    def _get_ref_char_grams(self, doc_id: int) -> Set[str]:
        grams = self._char_gram_cache.get(doc_id)
        if grams is None:
            grams = _char_ngrams(self._ref_texts[doc_id], self.char_ngram_n)
            if len(self._char_gram_cache) < 8192:
                self._char_gram_cache[doc_id] = grams
        return grams

    def _get_ref_word_grams(self, doc_id: int) -> Set[str]:
        grams = self._word_gram_cache.get(doc_id)
        if grams is None:
            grams = _word_ngrams(self._ref_texts[doc_id], self.word_ngram_n)
            if len(self._word_gram_cache) < 8192:
                self._word_gram_cache[doc_id] = grams
        return grams

    def check(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Return match info dict if prompt leaks any MaXIFE reference, else None."""
        norm = normalize_text_for_dedup(prompt)
        if not norm:
            return None

        if norm in self._exact_set:
            return {"reason": "exact", "jaccard": 1.0}

        tau = self.jaccard_threshold

        # Check word 8-gram overlap first (fast, fewer grams on space-delimited languages)
        w_grams = _word_ngrams(norm, self.word_ngram_n)
        if w_grams:
            q_len = len(w_grams)
            min_len = math.ceil(tau * q_len)
            max_len = math.floor(q_len / tau)
            cand_ids: Set[int] = set()
            for h in set(_prefix_hashes(w_grams, tau)):
                postings = self._word_index.get(h)
                if postings:
                    cand_ids.update(postings)
            for doc_id in cand_ids:
                r_len = self._ref_word_lens[doc_id]
                if r_len < min_len or r_len > max_len:
                    continue
                sim = _jaccard(w_grams, self._get_ref_word_grams(doc_id))
                if sim >= tau:
                    return {"reason": "word_ngram", "jaccard": round(sim, 4), "ref_doc_id": doc_id}

        # Check char 20-gram overlap (works across ALL scripts including CJK/Indic)
        c_grams = _char_ngrams(norm, self.char_ngram_n)
        if c_grams:
            q_len = len(c_grams)
            min_len = math.ceil(tau * q_len)
            max_len = math.floor(q_len / tau)
            cand_ids = set()
            for h in set(_prefix_hashes(c_grams, tau)):
                postings = self._char_index.get(h)
                if postings:
                    cand_ids.update(postings)
            for doc_id in cand_ids:
                r_len = self._ref_char_lens[doc_id]
                if r_len < min_len or r_len > max_len:
                    continue
                sim = _jaccard(c_grams, self._get_ref_char_grams(doc_id))
                if sim >= tau:
                    return {"reason": "char_ngram", "jaccard": round(sim, 4), "ref_doc_id": doc_id}

        return None

    def is_leaked(self, prompt: str) -> bool:
        return self.check(prompt) is not None


# ---------------------------------------------------------------------------
# Language-Aware Token Estimator
# ---------------------------------------------------------------------------

def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF      # CJK Unified Ideographs
        or 0x3400 <= code <= 0x4DBF   # CJK Extension A
        or 0x3040 <= code <= 0x30FF   # Hiragana & Katakana
        or 0xAC00 <= code <= 0xD7AF   # Hangul Syllables
        or 0x3000 <= code <= 0x303F   # CJK Punctuation
        or 0xFF00 <= code <= 0xFFEF   # Fullwidth forms
    )


def _is_indic_or_complex_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x0900 <= code <= 0x0DFF      # Devanagari, Bengali, Gurmukhi, Gujarati, Oriya, Tamil, Telugu, Kannada, Malayalam, Sinhala
        or 0x0400 <= code <= 0x052F   # Cyrillic
        or 0x0530 <= code <= 0x058F   # Armenian
        or 0x10A0 <= code <= 0x10FF   # Georgian
        or 0x0600 <= code <= 0x06FF   # Arabic
    )


def estimate_tokens(
    prompt: str,
    response: str,
    language: str = "english",
    tokenizer: Optional[Any] = None,
    messages: Optional[Sequence[Dict[str, str]]] = None,
) -> int:
    """Estimate exact or language-aware token length for a prompt + response pair."""
    if tokenizer is not None:
        msgs = list(messages) if messages is not None else [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
        try:
            ids = _apply_chat_template_ids(tokenizer, msgs, add_generation_prompt=False)
            if ids:
                return max(1, len(ids))
        except Exception:
            try:
                ids = tokenizer.encode((prompt or "") + "\n" + (response or ""))
                return max(1, len(ids))
            except Exception:
                pass

    text = f"{prompt or ''}\n{response or ''}"
    cjk_count = 0
    complex_count = 0
    latin_buf: List[str] = []
    for ch in text:
        if _is_cjk_char(ch):
            cjk_count += 1
            latin_buf.append(" ")
        elif _is_indic_or_complex_char(ch):
            complex_count += 1
            latin_buf.append(" ")
        else:
            latin_buf.append(ch)

    latin_text = "".join(latin_buf)
    latin_words = [w for w in latin_text.split() if w]

    # Calibrated against multilingual BPE tokenizers (Qwen2.5 / Llama-3 / Gemma-2):
    # - CJK chars average ~1.1 tokens/char
    # - Indic/Cyrillic/Armenian/Georgian average ~0.68 tokens/char
    # - Latin words average ~1.35 tokens/word (+16 chat template framing tokens)
    est = (
        cjk_count * 1.10
        + complex_count * 0.68
        + len(latin_words) * 1.35
        + 16.0
    )
    if language in ("zulu", "malagasy", "quechua", "turkish", "filipino") and len(latin_words) > 0:
        # Agglutinative / lower-resource Latin-script languages fragment more under BPE
        est += len(latin_words) * 0.35
    return max(1, int(round(est)))


# ---------------------------------------------------------------------------
# Battle-Tested Assistant-Only SFT Masking (Zero TRL Dependency)
# ---------------------------------------------------------------------------

def _extract_id_list(encoded: Any) -> List[int]:
    """Normalize return values of tokenizer.apply_chat_template(..., tokenize=True)."""
    if encoded is None:
        return []
    if isinstance(encoded, dict) or hasattr(encoded, "get"):
        val = encoded.get("input_ids")
        if val is not None:
            encoded = val
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, (list, tuple)) and encoded and isinstance(encoded[0], (list, tuple)):
        encoded = encoded[0]
    return [int(x) for x in encoded]


def _apply_chat_template_ids(
    tokenizer: Any,
    messages: Sequence[Dict[str, str]],
    add_generation_prompt: bool,
) -> List[int]:
    raw = tokenizer.apply_chat_template(
        list(messages),
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
    )
    return _extract_id_list(raw)


def _get_eos_ids(tokenizer: Any) -> Tuple[Optional[int], Set[int]]:
    eos = getattr(tokenizer, "eos_token_id", None)
    if eos is None:
        return None, set()
    if isinstance(eos, (list, tuple, set)):
        valid = [int(x) for x in eos if x is not None]
        return (valid[0] if valid else None), set(valid)
    return int(eos), {int(eos)}


def build_assistant_only_example(
    messages: Sequence[Dict[str, str]],
    tokenizer: Any,
    max_length: int = 1536,
) -> Optional[Dict[str, List[int]]]:
    """Build assistant-only masked SFT training example from chat messages.

    - Tokenizes prompt prefix via apply_chat_template(prompt_messages, add_generation_prompt=True)
    - Tokenizes full conversation via apply_chat_template(messages, add_generation_prompt=False)
    - Ensures trailing EOS token if missing
    - Verifies prefix match (or longest matching prefix up to len(prompt_ids))
    - Sets labels = [-100] * prompt_len + full_ids[prompt_len:]
    - Truncates to max_length; returns None if prompt exceeds max_length or no valid
      supervised assistant tokens remain (preventing NaN loss!).
    """
    if max_length < 2 or not messages:
        return None

    # Locate the final assistant turn
    last_asst_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "assistant":
            last_asst_idx = idx
            break
    if last_asst_idx <= 0:
        return None

    asst_content = messages[last_asst_idx].get("content")
    if not isinstance(asst_content, str) or not asst_content.strip():
        return None

    trimmed_messages = list(messages[: last_asst_idx + 1])
    prompt_messages = list(messages[:last_asst_idx])

    prompt_ids = _apply_chat_template_ids(
        tokenizer, prompt_messages, add_generation_prompt=True
    )
    full_ids = _apply_chat_template_ids(
        tokenizer, trimmed_messages, add_generation_prompt=False
    )
    if not full_ids or not prompt_ids:
        return None

    primary_eos, all_eos = _get_eos_ids(tokenizer)
    if primary_eos is not None and full_ids[-1] not in all_eos:
        full_ids = list(full_ids) + [primary_eos]

    # Verify exact prefix match; fall back to longest matching prefix up to len(prompt_ids)
    if len(full_ids) >= len(prompt_ids) and full_ids[: len(prompt_ids)] == prompt_ids:
        prompt_len = len(prompt_ids)
    else:
        limit = min(len(prompt_ids), len(full_ids))
        prompt_len = 0
        while prompt_len < limit and full_ids[prompt_len] == prompt_ids[prompt_len]:
            prompt_len += 1
        if prompt_len == 0:
            # Safety guard: chat template did not produce an aligned prefix
            return None

    if prompt_len >= len(full_ids) or prompt_len >= max_length:
        return None

    labels = [-100] * prompt_len + list(full_ids[prompt_len:])

    # Truncate to max_length
    input_ids = list(full_ids[:max_length])
    labels = labels[:max_length]
    attention_mask = [1] * len(input_ids)

    # Guard against NaN causal-LM loss (causal shift compares logits[:-1] vs labels[1:])
    if len(input_ids) < 2 or not any(lbl != -100 for lbl in labels[1:]):
        return None

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


class AssistantOnlySFTDataset:
    """Map-style PyTorch dataset producing assistant-only masked SFT examples.

    Lazily imports torch only when tensors are requested so the module remains
    importable in pure Python stdlib environments.
    """

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: Any,
        max_length: int = 1536,
        return_tensors: bool = False,
    ) -> None:
        self.max_length = int(max_length)
        self.return_tensors = bool(return_tensors)
        self.examples: List[Dict[str, List[int]]] = []
        self.kept_indices: List[int] = []
        self.skipped_count: int = 0

        for idx, rec in enumerate(records):
            messages = rec.get("messages")
            if not messages:
                prompt = rec.get("prompt", "")
                response = rec.get("response", "")
                if prompt and response:
                    messages = [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": response},
                    ]
                else:
                    self.skipped_count += 1
                    continue
            ex = build_assistant_only_example(messages, tokenizer, max_length=self.max_length)
            if ex is None:
                self.skipped_count += 1
                continue
            self.examples.append(ex)
            self.kept_indices.append(idx)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        ex = self.examples[index]
        if not self.return_tensors:
            return ex
        import torch  # type: ignore

        return {
            "input_ids": torch.tensor(ex["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(ex["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(ex["labels"], dtype=torch.long),
        }


class AssistantOnlyDataCollator:
    """Dynamic right-padding collator for assistant-only SFT training.

    Lazily imports torch inside __call__ for pure-Python compatibility.
    """

    def __init__(
        self,
        pad_token_id: int,
        label_pad_token_id: int = -100,
        pad_to_multiple_of: Optional[int] = 8,
    ) -> None:
        self.pad_token_id = int(pad_token_id)
        self.label_pad_token_id = int(label_pad_token_id)
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        import torch  # type: ignore

        if not features:
            raise ValueError("AssistantOnlyDataCollator received an empty batch.")

        def _as_list(val: Any) -> List[int]:
            if hasattr(val, "tolist"):
                return [int(x) for x in val.tolist()]
            return [int(x) for x in val]

        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of and self.pad_to_multiple_of > 1:
            rem = max_len % self.pad_to_multiple_of
            if rem != 0:
                max_len += self.pad_to_multiple_of - rem

        batch_input_ids: List[List[int]] = []
        batch_attention_mask: List[List[int]] = []
        batch_labels: List[List[int]] = []

        for f in features:
            inp = _as_list(f["input_ids"])
            mask = _as_list(f.get("attention_mask", [1] * len(inp)))
            lbl = _as_list(f["labels"])
            pad_len = max_len - len(inp)
            batch_input_ids.append(inp + [self.pad_token_id] * pad_len)
            batch_attention_mask.append(mask + [0] * pad_len)
            batch_labels.append(lbl + [self.label_pad_token_id] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# Candidate Pool Construction from Verified Ungated Hugging Face Datasets
# ---------------------------------------------------------------------------

def _make_record(
    rec_id: str,
    source: str,
    language: str,
    prompt: str,
    response: str,
    explicit_constraints: Optional[Any] = None,
    tokenizer: Optional[Any] = None,
) -> Dict[str, Any]:
    spec = MAXIFE_LANGUAGES[language]
    tags = detect_constraint_tags(prompt, explicit_constraints=explicit_constraints)
    constraint_group = assign_constraint_group(tags)
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ]
    char_len = len(prompt) + len(response)
    est_tokens = estimate_tokens(
        prompt, response, language=language, tokenizer=tokenizer, messages=messages
    )
    return {
        "id": rec_id,
        "source": source,
        "language": language,
        "resource_tier": spec.resource_tier,
        "constraint_group": constraint_group,
        "constraint_tags": tags,
        "group_key": f"{language}::{constraint_group}",
        "messages": messages,
        "prompt": prompt,
        "response": response,
        "char_len": char_len,
        "est_tokens": est_tokens,
    }


class _Reservoir:
    """Deterministic Algorithm-R reservoir sampler for uniform streaming sampling."""

    def __init__(self, capacity: int, rng: random.Random) -> None:
        self.capacity = max(0, int(capacity))
        self.rng = rng
        self.seen = 0
        self.items: List[Dict[str, Any]] = []

    def add(self, item: Dict[str, Any]) -> None:
        if self.capacity <= 0:
            return
        self.seen += 1
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            j = self.rng.randrange(self.seen)
            if j < self.capacity:
                self.items[j] = item


def _extract_tulu_pair(row: Dict[str, Any]) -> Tuple[str, str]:
    prompt = (row.get("prompt") or "").strip()
    response = ""
    messages = row.get("messages") or []
    if isinstance(messages, list):
        if not prompt:
            for msg in messages:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    prompt = str(msg.get("content") or "").strip()
                    if prompt:
                        break
        for msg in reversed(messages):
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                response = str(msg.get("content") or "").strip()
                if response:
                    break
    return prompt, response


def build_candidate_pool(
    maxife_dir: str | Path,
    output_dir: str | Path,
    max_aya_per_lang: int = 1000,
    max_tulu: int = 4000,
    include_argilla: bool = False,
    max_argilla: int = 2000,
    tokenizer_name: Optional[str] = None,
    seed: int = 42,
    jaccard_threshold: float = 0.65,
) -> Dict[str, Any]:
    """Download, filter, tag, and write the standardized leakage-free candidate pool."""
    from datasets import load_dataset  # type: ignore

    t0 = time.perf_counter()
    set_global_seed(seed)
    rng = random.Random(seed)
    out_dir = ensure_dir(output_dir)

    tokenizer = None
    if tokenizer_name:
        from transformers import AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=False)

    leakage_filter = LeakageFilter.from_maxife_dir(
        maxife_dir, jaccard_threshold=jaccard_threshold
    )

    stats: Dict[str, Any] = {
        "seed": seed,
        "jaccard_threshold": jaccard_threshold,
        "maxife_reference_prompts": leakage_filter.num_references,
        "tokenizer_name": tokenizer_name,
        "sources_requested": {
            "aya_max_per_lang": max_aya_per_lang,
            "tulu_max": max_tulu,
            "include_argilla": include_argilla,
            "argilla_max": max_argilla if include_argilla else 0,
        },
        "dropped": {
            "empty_or_malformed": 0,
            "unmapped_language": 0,
            "leakage_exact": 0,
            "leakage_word_ngram": 0,
            "leakage_char_ngram": 0,
            "internal_duplicate": 0,
        },
        "scanned": {
            "aya": 0,
            "tulu3": 0,
            "argilla": 0,
        },
    }

    seen_norm_prompts: Set[str] = set()

    def _accept_prompt(prompt: str, response: str) -> bool:
        if not prompt or not response or len(prompt.strip()) < 4 or len(response.strip()) < 2:
            stats["dropped"]["empty_or_malformed"] += 1
            return False
        norm = normalize_text_for_dedup(prompt)
        if not norm:
            stats["dropped"]["empty_or_malformed"] += 1
            return False
        if norm in seen_norm_prompts:
            stats["dropped"]["internal_duplicate"] += 1
            return False
        leak = leakage_filter.check(prompt)
        if leak is not None:
            reason = leak["reason"]
            key = f"leakage_{reason}"
            stats["dropped"][key] = stats["dropped"].get(key, 0) + 1
            return False
        seen_norm_prompts.add(norm)
        return True

    # 1. CohereLabs/aya_dataset (19 seen MaXIFE languages; 4 strictly unseen zero-shot)
    aya_reservoirs: Dict[str, _Reservoir] = {
        lang: _Reservoir(max_aya_per_lang, rng) for lang in sorted(set(AYA_CODE_TO_MAXIFE_LANG.values()))
    }
    if max_aya_per_lang > 0:
        aya_ds = load_dataset("CohereLabs/aya_dataset", split="train")
        for idx, row in enumerate(aya_ds):
            stats["scanned"]["aya"] += 1
            code = str(row.get("language_code") or "").strip().lower()
            lang = AYA_CODE_TO_MAXIFE_LANG.get(code)
            if lang is None:
                stats["dropped"]["unmapped_language"] += 1
                continue
            prompt = str(row.get("inputs") or "").strip()
            response = str(row.get("targets") or "").strip()
            if not _accept_prompt(prompt, response):
                continue
            rec = _make_record(
                rec_id=f"aya_{lang}_{idx}",
                source="CohereLabs/aya_dataset",
                language=lang,
                prompt=prompt,
                response=response,
                explicit_constraints=None,
                tokenizer=tokenizer,
            )
            aya_reservoirs[lang].add(rec)

    # 2. allenai/tulu-3-sft-personas-instruction-following
    tulu_reservoir = _Reservoir(max_tulu, rng)
    if max_tulu > 0:
        tulu_ds = load_dataset("allenai/tulu-3-sft-personas-instruction-following", split="train")
        for idx, row in enumerate(tulu_ds):
            stats["scanned"]["tulu3"] += 1
            prompt, response = _extract_tulu_pair(row)
            if not _accept_prompt(prompt, response):
                continue
            raw_id = str(row.get("id") or idx)
            rec = _make_record(
                rec_id=f"tulu3_{raw_id}",
                source="allenai/tulu-3-sft-personas-instruction-following",
                language="english",
                prompt=prompt,
                response=response,
                explicit_constraints=row.get("constraints"),
                tokenizer=tokenizer,
            )
            tulu_reservoir.add(rec)

    # 3. Optional argilla/ifeval-like-data (config="filtered")
    argilla_reservoir = _Reservoir(max_argilla if include_argilla else 0, rng)
    if include_argilla and max_argilla > 0:
        argilla_ds = load_dataset("argilla/ifeval-like-data", "filtered", split="train")
        for idx, row in enumerate(argilla_ds):
            stats["scanned"]["argilla"] += 1
            prompt = str(row.get("instruction") or "").strip()
            response = str(row.get("response") or "").strip()
            if not _accept_prompt(prompt, response):
                continue
            rec = _make_record(
                rec_id=f"argilla_{idx}",
                source="argilla/ifeval-like-data",
                language="english",
                prompt=prompt,
                response=response,
                explicit_constraints=row.get("instruction_id_list"),
                tokenizer=tokenizer,
            )
            argilla_reservoir.add(rec)

    # Assemble deterministic pool ordering
    pool: List[Dict[str, Any]] = []
    for lang in sorted(aya_reservoirs.keys()):
        pool.extend(aya_reservoirs[lang].items)
    pool.extend(tulu_reservoir.items)
    pool.extend(argilla_reservoir.items)

    # Deterministic shuffle for clean downstream chunking
    rng.shuffle(pool)

    pool_path = out_dir / "candidate_pool.jsonl"
    write_jsonl(pool_path, pool)

    lang_counts = Counter(r["language"] for r in pool)
    tier_counts = Counter(r["resource_tier"] for r in pool)
    source_counts = Counter(r["source"] for r in pool)
    cg_counts = Counter(r["constraint_group"] for r in pool)
    total_est_tokens = sum(int(r["est_tokens"]) for r in pool)

    stats.update(
        {
            "pool_path": str(pool_path),
            "total_candidates": len(pool),
            "total_est_tokens": total_est_tokens,
            "source_counts": dict(sorted(source_counts.items())),
            "language_counts": dict(sorted(lang_counts.items())),
            "resource_tier_counts": dict(sorted(tier_counts.items())),
            "constraint_group_counts": dict(sorted(cg_counts.items())),
            "zero_shot_unseen_languages": sorted(
                lang for lang, spec in MAXIFE_LANGUAGES.items() if spec.aya_code is None
            ),
            "wall_clock_seconds": round(time.perf_counter() - t0, 3),
        }
    )

    stats_path = out_dir / "pool_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    return stats


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build leakage-free multilingual + constraint-aware SFT candidate pool."
    )
    ap.add_argument(
        "--maxife-dir",
        type=str,
        default="third_party/MaXIFE",
        help="Path to MaXIFE repo root containing data/input/*.jsonl.",
    )
    ap.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/data_pool",
        help="Output directory for candidate_pool.jsonl and pool_stats.json.",
    )
    ap.add_argument(
        "--max-aya-per-lang",
        type=int,
        default=1000,
        help="Maximum Aya samples per mapped MaXIFE language (19 seen languages).",
    )
    ap.add_argument(
        "--max-tulu",
        type=int,
        default=4000,
        help="Maximum Tulu-3 verifiable instruction-following samples.",
    )
    ap.add_argument(
        "--include-argilla",
        action="store_true",
        help="Also include argilla/ifeval-like-data (config='filtered').",
    )
    ap.add_argument(
        "--max-argilla",
        type=int,
        default=2000,
        help="Maximum Argilla samples when --include-argilla is enabled.",
    )
    ap.add_argument(
        "--tokenizer-name",
        type=str,
        default=None,
        help="Optional Hugging Face tokenizer name for exact est_tokens computation.",
    )
    ap.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    ap.add_argument(
        "--jaccard-threshold",
        type=float,
        default=0.65,
        help="N-gram Jaccard threshold for anti-leakage filtering against MaXIFE.",
    )
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    stats = build_candidate_pool(
        maxife_dir=args.maxife_dir,
        output_dir=args.output_dir,
        max_aya_per_lang=args.max_aya_per_lang,
        max_tulu=args.max_tulu,
        include_argilla=args.include_argilla,
        max_argilla=args.max_argilla,
        tokenizer_name=args.tokenizer_name,
        seed=args.seed,
        jaccard_threshold=args.jaccard_threshold,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
