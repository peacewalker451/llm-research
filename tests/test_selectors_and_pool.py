"""Pure stdlib unit tests for maxife_lab.data_pool, features, and selectors.

Runs cleanly on minimal Python 3.10+ with zero numpy, torch, or transformers.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence

from maxife_lab.config import MAXIFE_LANGUAGES, read_jsonl, write_jsonl
from maxife_lab.data_pool import (
    AssistantOnlySFTDataset,
    LeakageFilter,
    assign_constraint_group,
    build_assistant_only_example,
    detect_constraint_tags,
    estimate_tokens,
)
from maxife_lab.features import chunk_paths, parse_args as features_parse_args, plan_chunks
from maxife_lab.selectors import (
    ALL_SELECTOR_METHODS,
    QL_ABLATION_MODES,
    PoolFeatures,
    load_pool_and_features,
    main as selectors_main,
    run_selector,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MAXIFE_INPUT_DIR = REPO_ROOT / "third_party" / "MaXIFE" / "data" / "input"


class MockChatTokenizer:
    """Realistic lightweight chat-template tokenizer for pure-Python masking tests."""

    eos_token_id = 2
    pad_token_id = 0

    def __init__(self, emit_eos: bool = True, bpe_boundary_merge: bool = False) -> None:
        self.emit_eos = emit_eos
        self.bpe_boundary_merge = bpe_boundary_merge

    def _encode_text(self, text: str) -> List[int]:
        # Deterministic byte-chunked pseudo-tokens >= 10 (reserving < 10 for specials)
        raw = text.encode("utf-8")
        tokens: List[int] = []
        for i in range(0, len(raw), 2):
            chunk = raw[i : i + 2]
            val = 10 + (chunk[0] * 31 + (chunk[1] if len(chunk) > 1 else 0)) % 9000
            tokens.append(val)
        return tokens

    def apply_chat_template(
        self,
        messages: Sequence[Dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ) -> List[int]:
        ids: List[int] = [1]  # BOS
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            if role == "system":
                ids.extend([3])
            elif role == "user":
                ids.extend([4])
            elif role == "assistant":
                ids.extend([5])
            else:
                ids.extend([6])
            ids.extend(self._encode_text(content))
            ids.append(7)  # turn end
        if add_generation_prompt:
            ids.append(5)  # assistant header
            if self.bpe_boundary_merge:
                ids.append(8)  # trailing space token that merges when response follows
        else:
            if self.emit_eos:
                ids.append(self.eos_token_id)
        return ids


def _build_synthetic_multilingual_pool(seed: int = 123) -> tuple[List[Dict[str, Any]], PoolFeatures]:
    """Create a realistic skewed multilingual x constraint pool with nonlinear difficulty."""
    rng = random.Random(seed)
    dim = 12

    # Realistic skew: English dominates (72 samples), mid/high (18 each), low-resource (12 each)
    lang_specs = [
        ("english", 72, (120, 260)),
        ("chinese", 20, (80, 160)),
        ("japanese", 20, (80, 160)),
        ("hindi", 16, (90, 170)),
        ("zulu", 12, (70, 140)),
        ("malagasy", 12, (70, 140)),
    ]
    constraints = ["keywords", "length", "format", "marks"]

    # Well-separated language centroids & constraint direction vectors
    lang_centers: Dict[str, List[float]] = {}
    for li, (lang, _, _) in enumerate(lang_specs):
        vec = [0.0] * dim
        vec[(li * 2) % dim] = 3.0
        vec[(li * 2 + 1) % dim] = 2.0
        lang_centers[lang] = vec

    cg_vecs: Dict[str, List[float]] = {}
    for ci, cg in enumerate(constraints):
        cg_vecs[cg] = [rng.gauss(0.0, 0.7) for _ in range(dim)]

    records: List[Dict[str, Any]] = []
    embeddings: List[List[float]] = []
    token_lengths: List[int] = []
    response_nll: List[float] = []
    response_entropy: List[float] = []

    idx_counter = 0
    for lang, count, (tok_lo, tok_hi) in lang_specs:
        tier = MAXIFE_LANGUAGES[lang].resource_tier
        center = lang_centers[lang]
        for k in range(count):
            # Make English have all 4 constraints; low-resource mostly general + 1-2 constraints
            if lang == "english":
                cg = constraints[k % len(constraints)]
            elif tier == "low":
                cg = "general" if k % 3 != 0 else constraints[k % 2]
            else:
                cg = constraints[k % 3] if k % 4 != 0 else "general"

            cg_offset = cg_vecs.get(cg, [0.0] * dim)
            # Add some boundary-ambiguous points & sharp nonlinear difficulty regions
            ambiguous = (k % 7 == 0)
            if ambiguous:
                other_lang = lang_specs[(lang_specs.index((lang, count, (tok_lo, tok_hi))) + 1) % len(lang_specs)][0]
                base_vec = [0.5 * center[j] + 0.5 * lang_centers[other_lang][j] for j in range(dim)]
            else:
                base_vec = center

            emb = [base_vec[j] + 0.5 * cg_offset[j] + rng.gauss(0.0, 0.35) for j in range(dim)]
            norm = math.sqrt(sum(v * v for v in emb)) or 1.0
            emb_unit = [v / norm for v in emb]

            # Strong nonlinear difficulty function (quadratic + localized RBF bump) so
            # quasi-linear ridge strictly improves fit over global linear ridge!
            linear_part = 0.4 * emb[0] - 0.3 * emb[1]
            nonlinear_part = 1.2 * math.sin(emb[0] * emb[2]) + 0.8 * (emb[3] ** 2 - emb[4] ** 2)
            if cg in ("marks", "keywords"):
                nonlinear_part += 0.7 * abs(emb[5])
            nll = max(0.2, 2.0 + linear_part + nonlinear_part + rng.gauss(0.0, 0.08))
            ent = max(0.1, 1.4 + 0.6 * abs(nonlinear_part) + rng.gauss(0.0, 0.1))

            # Make English responses noticeably longer so length_top strongly favors English
            tok = rng.randint(tok_lo, tok_hi)
            if lang == "english":
                tok += 140

            prompt = f"[{lang}/{cg}] Synthetic prompt #{idx_counter}"
            response = f"Synthetic response #{idx_counter} " * 5
            records.append(
                {
                    "id": f"syn_{lang}_{idx_counter}",
                    "source": "synthetic",
                    "language": lang,
                    "resource_tier": tier,
                    "constraint_group": cg,
                    "constraint_tags": [cg],
                    "group_key": f"{lang}::{cg}",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": response},
                    ],
                    "prompt": prompt,
                    "response": response,
                    "char_len": len(prompt) + len(response),
                    "est_tokens": tok,
                }
            )
            embeddings.append(emb_unit)
            token_lengths.append(tok)
            response_nll.append(nll)
            response_entropy.append(ent)
            idx_counter += 1

    features = PoolFeatures(
        embeddings=embeddings,
        token_lengths=token_lengths,
        response_nll=response_nll,
        response_entropy=response_entropy,
        valid_mask=[True] * len(records),
    )
    return records, features


@unittest.skipUnless(
    (MAXIFE_INPUT_DIR / "english.jsonl").is_file() and (MAXIFE_INPUT_DIR / "chinese.jsonl").is_file(),
    "Requires cloned third_party/MaXIFE",
)
class TestLeakageFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.en_path = MAXIFE_INPUT_DIR / "english.jsonl"
        cls.zh_path = MAXIFE_INPUT_DIR / "chinese.jsonl"
        cls.en_rows = read_jsonl(cls.en_path)
        cls.zh_rows = read_jsonl(cls.zh_path)
        cls.lfilter = LeakageFilter.from_jsonl_files(
            [cls.en_path, cls.zh_path], jaccard_threshold=0.65
        )

    def test_exact_english_and_chinese_prompts_rejected(self) -> None:
        self.assertGreater(self.lfilter.num_references, 1000)

        en_prompt = self.en_rows[0]["prompt"]
        hit_en = self.lfilter.check(en_prompt)
        self.assertIsNotNone(hit_en)
        self.assertEqual(hit_en["reason"], "exact")

        # Case & extra whitespace variation still caught as exact after NFKC normalization
        en_variant = "   " + en_prompt.upper().replace(" ", "   ") + "\n"
        hit_en_var = self.lfilter.check(en_variant)
        self.assertIsNotNone(hit_en_var)
        self.assertEqual(hit_en_var["reason"], "exact")

        zh_prompt = self.zh_rows[1]["prompt"]
        hit_zh = self.lfilter.check(zh_prompt)
        self.assertIsNotNone(hit_zh)
        self.assertEqual(hit_zh["reason"], "exact")

    def test_near_duplicate_english_and_chinese_rejected(self) -> None:
        # Lightly paraphrase the tail of a long English MaXIFE prompt (high Jaccard >= 0.65)
        en_prompt = self.en_rows[3]["prompt"]
        en_near = en_prompt.replace("between 50 and 100", "between 60 and 110") + " Thank you!"
        hit_en = self.lfilter.check(en_near)
        self.assertIsNotNone(hit_en)
        self.assertIn(hit_en["reason"], ("word_ngram", "char_ngram"))
        self.assertGreaterEqual(hit_en["jaccard"], 0.65)

        # Lightly edit a real Chinese MaXIFE prompt (no spaces -> caught by char 20-gram index!)
        zh_prompt = self.zh_rows[3]["prompt"]
        zh_near = zh_prompt.replace("50到100", "60到120") + " 请认真作答。"
        hit_zh = self.lfilter.check(zh_near)
        self.assertIsNotNone(hit_zh)
        self.assertEqual(hit_zh["reason"], "char_ngram")
        self.assertGreaterEqual(hit_zh["jaccard"], 0.65)

    def test_unrelated_prompts_pass(self) -> None:
        unrelated_prompts = [
            "Explain how sourdough fermentation produces lactic acid and carbon dioxide in home baking.",
            "Write a Python function that computes the greatest common divisor of two integers using Euclid's algorithm.",
            "请详细介绍宋代青瓷的烧制工艺、釉色特点以及代表性窑口，并举出两个历史文物案例。",
            "日本の新幹線が定時運行を維持するために採用している保線・運行管理システムについて説明してください。",
        ]
        for p in unrelated_prompts:
            self.assertFalse(self.lfilter.is_leaked(p), f"Unexpected false positive on: {p}")


class TestConstraintAutoTagger(unittest.TestCase):
    def test_english_prompts(self) -> None:
        tags1 = detect_constraint_tags(
            "Respond in JSON format with an ordered list of 3 tips and keep your word count between 50 and 100 words."
        )
        self.assertIn("format", tags1)
        self.assertIn("length", tags1)

        tags2 = detect_constraint_tags(
            "Enclose your entire response in double quotes. Avoid using any commas throughout your response. "
            "The phrase 'solar energy' must appear at least 3 times."
        )
        self.assertIn("marks", tags2)
        self.assertIn("keywords", tags2)
        self.assertEqual(assign_constraint_group(tags2), "marks")

        tags3 = detect_constraint_tags(
            "Your response must contain at least 2 citations in [x] format, include 3 emojis, "
            "and the first sentence of your response should be exactly the same as the last sentence."
        )
        self.assertIn("citation", tags3)
        self.assertIn("emoji", tags3)
        self.assertIn("repeat", tags3)
        self.assertEqual(assign_constraint_group(tags3), "citation")

        tags4 = detect_constraint_tags(
            "Please provide your response in Japanese using a formal academic tone."
        )
        self.assertIn("language_switch", tags4)
        self.assertIn("style_tone", tags4)

        tags_gen = detect_constraint_tags("What causes the northern lights in the Earth's atmosphere?")
        self.assertEqual(tags_gen, ["general"])
        self.assertEqual(assign_constraint_group(tags_gen), "general")

    def test_chinese_and_japanese_prompts(self) -> None:
        zh_tags = detect_constraint_tags(
            "你的回复的字数应该在50到100之间。必须包含一个有序列表，且避免使用任何逗号，用双引号包裹整个回复。"
        )
        self.assertIn("length", zh_tags)
        self.assertIn("format", zh_tags)
        self.assertIn("marks", zh_tags)

        zh_kw_rep = detect_constraint_tags(
            "在你的回复中，词语\"免疫疗法\"应最少出现3次。你的回复的第一句话应该和最后一句完全相同。请用中文回答。"
        )
        self.assertIn("keywords", zh_kw_rep)
        self.assertIn("repeat", zh_kw_rep)
        self.assertIn("language_switch", zh_kw_rep)

        jp_tags = detect_constraint_tags(
            "回答の文字数は50字から100字の間でなければなりません。3項目の番号付きリストを含め、カンマ（、）を一切使用しないでください。"
        )
        self.assertIn("length", jp_tags)
        self.assertIn("format", jp_tags)
        self.assertIn("marks", jp_tags)

        jp_cite = detect_constraint_tags(
            "回答の中に少なくとも2個の引用を含める必要があり、引用内容は[x]の形式で表示しなければなりません。語句\"地球外生命\"はちょうど4回出現する必要があります。"
        )
        self.assertIn("citation", jp_cite)
        self.assertIn("keywords", jp_cite)

    def test_explicit_tulu3_and_ifeval_constraints(self) -> None:
        tags = detect_constraint_tags(
            "Write a short reflection on urban gardens.",
            explicit_constraints=[
                "length_constraints:number_words",
                "keywords:forbidden_words",
                "punctuation:no_comma",
                "detectable_format:json_format",
                "combination:repeat_prompt",
                "language:response_language",
            ],
        )
        for expected in ("length", "keywords", "marks", "format", "repeat", "language_switch"):
            self.assertIn(expected, tags)

        # JSON-encoded string list format
        tags_str = detect_constraint_tags(
            "Tell a story.",
            explicit_constraints='["startend:quotation", "style:humorous"]',
        )
        self.assertIn("marks", tags_str)
        self.assertIn("style_tone", tags_str)

    def test_language_aware_token_estimator(self) -> None:
        tok_en = estimate_tokens("Explain gravity briefly.", "Gravity pulls masses together.", language="english")
        tok_zh = estimate_tokens("请简述万有引力定律的核心内容。", "任意两个物体之间都存在相互吸引的引力。", language="chinese")
        tok_hi = estimate_tokens("गुरुत्वाकर्षण का संक्षिप्त परिचय दें।", "गुरुत्वाकर्षण दो पिंडों के बीच का आकर्षण बल है।", language="hindi")
        self.assertGreater(tok_en, 15)
        self.assertGreater(tok_zh, 30)
        self.assertGreater(tok_hi, 30)


class TestAssistantOnlyMasking(unittest.TestCase):
    def test_exact_prompt_masking_and_assistant_labels(self) -> None:
        tok = MockChatTokenizer(emit_eos=True)
        msgs = [
            {"role": "user", "content": "Summarize climate adaptation in two sentences."},
            {"role": "assistant", "content": "Adaptation reduces climate vulnerability through resilient infrastructure."},
        ]
        prompt_ids = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
        full_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)

        ex = build_assistant_only_example(msgs, tok, max_length=512)
        self.assertIsNotNone(ex)
        assert ex is not None
        self.assertEqual(ex["input_ids"], full_ids)
        self.assertEqual(ex["attention_mask"], [1] * len(full_ids))
        self.assertEqual(ex["labels"][: len(prompt_ids)], [-100] * len(prompt_ids))
        self.assertEqual(ex["labels"][len(prompt_ids) :], full_ids[len(prompt_ids) :])
        self.assertEqual(ex["input_ids"][-1], tok.eos_token_id)

    def test_missing_eos_appended_and_bpe_prefix_alignment(self) -> None:
        tok = MockChatTokenizer(emit_eos=False, bpe_boundary_merge=True)
        msgs = [
            {"role": "user", "content": "List three primary colors."},
            {"role": "assistant", "content": "Red, blue, and yellow."},
        ]
        prompt_ids = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)
        ex = build_assistant_only_example(msgs, tok, max_length=256)
        self.assertIsNotNone(ex)
        assert ex is not None
        # Trailing EOS must have been appended
        self.assertEqual(ex["input_ids"][-1], tok.eos_token_id)
        self.assertEqual(ex["labels"][-1], tok.eos_token_id)
        # Longest matching prefix is len(prompt_ids) - 1 due to simulated BPE boundary token
        expected_prefix = len(prompt_ids) - 1
        self.assertEqual(ex["labels"][:expected_prefix], [-100] * expected_prefix)
        self.assertTrue(all(lbl != -100 for lbl in ex["labels"][expected_prefix:]))

    def test_overlong_prompt_returns_none_and_truncation_keeps_valid_labels(self) -> None:
        tok = MockChatTokenizer(emit_eos=True)
        msgs = [
            {"role": "user", "content": "A " * 80},
            {"role": "assistant", "content": "B " * 40},
        ]
        prompt_ids = tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True)

        # Prompt exceeds max_length -> must return None (preventing NaN loss)
        self.assertIsNone(build_assistant_only_example(msgs, tok, max_length=len(prompt_ids)))
        self.assertIsNone(build_assistant_only_example(msgs, tok, max_length=len(prompt_ids) - 5))

        # Truncate mid-response -> exact max_length with valid non--100 assistant labels
        trunc_len = len(prompt_ids) + 10
        ex = build_assistant_only_example(msgs, tok, max_length=trunc_len)
        self.assertIsNotNone(ex)
        assert ex is not None
        self.assertEqual(len(ex["input_ids"]), trunc_len)
        self.assertEqual(len(ex["labels"]), trunc_len)
        self.assertEqual(ex["labels"][: len(prompt_ids)], [-100] * len(prompt_ids))
        self.assertEqual(sum(1 for x in ex["labels"] if x != -100), 10)

        # Empty assistant response returns None
        self.assertIsNone(
            build_assistant_only_example(
                [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "   "}],
                tok,
                max_length=128,
            )
        )

    def test_dataset_skips_invalid_examples_in_pure_python(self) -> None:
        tok = MockChatTokenizer(emit_eos=True)
        records = [
            {"messages": [{"role": "user", "content": "Short prompt"}, {"role": "assistant", "content": "Good answer"}]},
            {"messages": [{"role": "user", "content": "Long " * 100}, {"role": "assistant", "content": "Cut off"}]},
            {"messages": [{"role": "user", "content": "Empty answer"}, {"role": "assistant", "content": ""}]},
        ]
        ds = AssistantOnlySFTDataset(records, tok, max_length=40, return_tensors=False)
        self.assertEqual(len(ds), 1)
        self.assertEqual(ds.skipped_count, 2)
        self.assertEqual(ds.kept_indices, [0])


class TestFeaturesPurePythonHelpers(unittest.TestCase):
    def test_plan_chunks_and_cli_parsing(self) -> None:
        chunks = plan_chunks(1200, 512)
        self.assertEqual(chunks, [(0, 512), (512, 1024), (1024, 1200)])
        npz_p, meta_p = chunk_paths(Path("/tmp/ckpts"), 0, 512)
        self.assertTrue(npz_p.name.endswith(".npz"))
        self.assertTrue(meta_p.name.endswith(".meta.jsonl"))

        args = features_parse_args(
            [
                "--pool", "pool.jsonl",
                "--model-name", "Qwen/Qwen2.5-3B-Instruct",
                "--output-dir", "out_feats",
                "--proj-dim", "128",
                "--save-mid-layer",
                "--checkpoint-every", "256",
            ]
        )
        self.assertEqual(args.proj_dim, 128)
        self.assertTrue(args.save_mid_layer)
        self.assertEqual(args.checkpoint_every, 256)


class TestSelectors(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records, cls.features = _build_synthetic_multilingual_pool(seed=123)
        cls.total_tokens = sum(cls.features.token_lengths)

    def test_all_7_selectors_budget_compliance_and_determinism(self) -> None:
        budget_frac = 0.20
        expected_budget_tokens = int(self.total_tokens * budget_frac)

        for method in ALL_SELECTOR_METHODS:
            res1 = run_selector(
                self.records, self.features, method=method, budget_fraction=budget_frac, seed=7
            )
            res2 = run_selector(
                self.records, self.features, method=method, budget_fraction=budget_frac, seed=7
            )
            # Determinism across repeated runs with identical seed
            self.assertEqual(res1["selected_indices"], res2["selected_indices"], f"Non-deterministic: {method}")
            self.assertEqual(res1["selected_ids"], res2["selected_ids"])
            self.assertEqual(res1["actual_selected_tokens"], res2["actual_selected_tokens"])
            # Unique valid indices
            self.assertEqual(len(res1["selected_indices"]), len(set(res1["selected_indices"])))
            self.assertEqual(res1["selected_count"], len(res1["selected_indices"]))

            if method == "full":
                self.assertEqual(res1["selected_count"], len(self.records))
                self.assertEqual(res1["actual_selected_tokens"], self.total_tokens)
            else:
                self.assertEqual(res1["budget_tokens"], expected_budget_tokens)
                self.assertLessEqual(res1["actual_selected_tokens"], expected_budget_tokens)
                # Tight token-budget utilization (>= 85% of budget)
                self.assertGreaterEqual(
                    res1["budget_utilization"], 0.85, f"Low utilization for {method}: {res1['budget_utilization']}"
                )

    def test_quota_protects_low_resource_languages(self) -> None:
        budget_frac = 0.20
        res_len = run_selector(self.records, self.features, method="length_top", budget_fraction=budget_frac, seed=1)
        res_rq = run_selector(self.records, self.features, method="random_quota", budget_fraction=budget_frac, seed=1)
        res_ql = run_selector(self.records, self.features, method="ql_select", budget_fraction=budget_frac, seed=1)
        res_sep = run_selector(
            self.records, self.features, method="lang_separability", budget_fraction=budget_frac, seed=1
        )

        # English responses are artificially longest, so length_top starves low-resource languages
        low_len = res_len["resource_tier_counts"].get("low", 0)
        low_rq = res_rq["resource_tier_counts"].get("low", 0)
        low_ql = res_ql["resource_tier_counts"].get("low", 0)
        low_sep = res_sep["resource_tier_counts"].get("low", 0)

        self.assertGreater(low_rq, low_len)
        self.assertGreater(low_ql, low_len)
        self.assertGreater(low_sep, low_len)
        # Both low-resource languages (zulu, malagasy) must be protected by hierarchical quotas
        for name, res in (("random_quota", res_rq), ("ql_select", res_ql), ("lang_separability", res_sep)):
            self.assertGreaterEqual(res["language_counts"].get("zulu", 0), 2, f"{name} starved zulu")
            self.assertGreaterEqual(res["language_counts"].get("malagasy", 0), 2, f"{name} starved malagasy")

    def test_lang_separability_prefers_high_margin_samples(self) -> None:
        res = run_selector(
            self.records, self.features, method="lang_separability", budget_fraction=0.20, seed=1
        )
        diag = res["diagnostics"]
        self.assertGreater(diag["mean_margin_selected"], diag["mean_margin_pool"])

    def test_ql_select_nonlinear_fit_and_all_4_ablations(self) -> None:
        budget_frac = 0.20
        results: Dict[str, Dict[str, Any]] = {}
        for mode in QL_ABLATION_MODES:
            res = run_selector(
                self.records,
                self.features,
                method="ql_select",
                budget_fraction=budget_frac,
                seed=7,
                ablate=mode,
            )
            results[mode] = res
            self.assertEqual(res["ablation"], mode)
            self.assertLessEqual(res["actual_selected_tokens"], res["budget_tokens"])
            self.assertGreaterEqual(res["budget_utilization"], 0.85)

        full_ql = results["none"]
        diag = full_ql["diagnostics"]
        # Quasi-linear local model should improve R^2 over global linear ridge on nonlinear target
        self.assertGreater(diag["ql_ridge_r2"], diag["global_ridge_r2"])
        self.assertGreaterEqual(diag["num_anchors"], 4)
        self.assertGreater(diag["sigma"], 0.0)
        self.assertEqual(diag["weights"], {"w_u": 0.35, "w_d": 0.40, "w_c": 0.25})

        # Verify ablation weight/quota switches actually took effect
        self.assertEqual(results["no_local"]["diagnostics"]["weights"]["w_d"], 0.0)
        self.assertEqual(results["no_uncertainty"]["diagnostics"]["weights"]["w_u"], 0.0)
        self.assertEqual(results["no_coverage"]["diagnostics"]["weights"]["w_c"], 0.0)
        self.assertFalse(results["no_quota"]["diagnostics"]["quota_enabled"])
        self.assertEqual(results["no_quota"]["diagnostics"]["phase1_count"], 0)

        # Distinct selections across ablations vs full QL-Select
        base_set = set(full_ql["selected_indices"])
        for mode in ("no_local", "no_uncertainty", "no_coverage", "no_quota"):
            self.assertNotEqual(
                set(results[mode]["selected_indices"]),
                base_set,
                f"Ablation '{mode}' unexpectedly produced identical selection to full ql_select",
            )

    def test_ql_select_fallback_without_entropy_and_without_nll(self) -> None:
        # Entropy absent -> falls back to residual magnitude |y - y_global|
        feat_no_ent = PoolFeatures(
            embeddings=self.features.embeddings,
            token_lengths=self.features.token_lengths,
            response_nll=self.features.response_nll,
            response_entropy=None,
            valid_mask=self.features.valid_mask,
        )
        res_no_ent = run_selector(self.records, feat_no_ent, method="ql_select", budget_fraction=0.15, seed=1)
        self.assertEqual(res_no_ent["diagnostics"]["target_source"], "response_nll")
        self.assertLessEqual(res_no_ent["actual_selected_tokens"], res_no_ent["budget_tokens"])

        # Both NLL & entropy absent -> falls back cleanly to token_length proxy
        feat_none = PoolFeatures(
            embeddings=self.features.embeddings,
            token_lengths=self.features.token_lengths,
            response_nll=None,
            response_entropy=None,
            valid_mask=self.features.valid_mask,
        )
        res_none = run_selector(self.records, feat_none, method="ql_select", budget_fraction=0.15, seed=1)
        self.assertEqual(res_none["diagnostics"]["target_source"], "token_length_proxy")
        self.assertLessEqual(res_none["actual_selected_tokens"], res_none["budget_tokens"])

    def test_cli_end_to_end_writes_valid_selected_indices_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            pool_path = tmp / "candidate_pool.jsonl"
            feat_path = tmp / "features.json"
            out_dir = tmp / "selections"

            write_jsonl(pool_path, self.records)
            feat_payload = {
                "last_hidden": self.features.embeddings,
                "token_length": self.features.token_lengths,
                "response_nll": self.features.response_nll,
                "response_entropy": self.features.response_entropy,
                "valid_mask": self.features.valid_mask,
            }
            feat_path.write_text(json.dumps(feat_payload), encoding="utf-8")

            # Also verify hash fallback when features_path is None
            loaded_recs, fallback_feats = load_pool_and_features(pool_path, None)
            self.assertEqual(len(loaded_recs), len(self.records))
            self.assertEqual(len(fallback_feats.embeddings), len(self.records))

            # Invoke CLI via subprocess to validate `python3 -m maxife_lab.selectors` entry point
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "maxife_lab.selectors",
                    "--pool",
                    str(pool_path),
                    "--features",
                    str(feat_path),
                    "--output-dir",
                    str(out_dir),
                    "--methods",
                    "all",
                    "--budgets",
                    "0.15",
                    "0.30",
                    "--seeds",
                    "1",
                    "7",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.returncode, 0)

            manifest_path = out_dir / "selection_manifest.json"
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            # 6 budgeted methods * 2 budgets * 2 seeds + 1 full method * 2 seeds = 26 runs
            self.assertEqual(len(manifest), 6 * 2 * 2 + 1 * 2)

            required_keys = {
                "method",
                "ablation",
                "seed",
                "budget_fraction",
                "budget_tokens",
                "actual_selected_tokens",
                "selected_count",
                "selected_indices",
                "selected_ids",
                "language_counts",
                "resource_tier_counts",
                "constraint_group_counts",
                "selection_seconds",
                "diagnostics",
            }
            for entry in manifest:
                art_path = Path(entry["path"])
                self.assertTrue(art_path.exists())
                art = json.loads(art_path.read_text(encoding="utf-8"))
                self.assertTrue(required_keys.issubset(set(art.keys())))
                if art["method"] != "full":
                    self.assertLessEqual(art["actual_selected_tokens"], art["budget_tokens"])

            # Also test CLI --ablate no_local via in-process main()
            ablate_dir = tmp / "ablate_out"
            with contextlib.redirect_stdout(io.StringIO()):
                selectors_main(
                    [
                        "--pool",
                        str(pool_path),
                        "--features",
                        str(feat_path),
                        "--output-dir",
                        str(ablate_dir),
                        "--methods",
                        "ql_select",
                        "--budgets",
                        "0.20",
                        "--seeds",
                        "1",
                        "--ablate",
                        "no_local",
                    ]
                )
            ablate_art = ablate_dir / "ql_select_no_local_b20pct_s1" / "selected_indices.json"
            self.assertTrue(ablate_art.exists())
            ablate_data = json.loads(ablate_art.read_text(encoding="utf-8"))
            self.assertEqual(ablate_data["ablation"], "no_local")
            self.assertEqual(ablate_data["diagnostics"]["weights"]["w_d"], 0.0)


if __name__ == "__main__":
    unittest.main()
