"""Unit tests for maxife_lab.maxife_bridge and maxife_lab.generate.

Uses Python stdlib ``unittest`` only and tests against the real official
``third_party/MaXIFE`` repository without mutating it.
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from maxife_lab import generate, maxife_bridge
from maxife_lab.config import ALL_11_CATEGORIES, ProgressReporter, detect_gpu_profile, read_jsonl, write_jsonl

REPO_ROOT = Path(__file__).resolve().parent.parent
MAXIFE_DIR = REPO_ROOT / "third_party" / "MaXIFE"
HAS_MAXIFE = (MAXIFE_DIR / "instructions.py").is_file()
SKIP_NO_MAXIFE = unittest.skipUnless(HAS_MAXIFE, "Requires cloned third_party/MaXIFE")


def _load_row_by_key(split_name: str, key: int) -> dict:
    path = MAXIFE_DIR / "data" / "input" / f"{split_name}.jsonl"
    for row in read_jsonl(path):
        if row["key"] == key:
            return row
    raise KeyError(f"Key {key} not found in {path}")


class TestEnsureAndLoadMaXIFE(unittest.TestCase):
    @SKIP_NO_MAXIFE
    def test_ensure_maxife_repo_succeeds_on_real_repo(self) -> None:
        resolved = maxife_bridge.ensure_maxife_repo(MAXIFE_DIR)
        self.assertEqual(resolved, MAXIFE_DIR.resolve())

    def test_ensure_maxife_repo_raises_when_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing = Path(tmpdir) / "nonexistent_maxife"
            with self.assertRaises(FileNotFoundError):
                maxife_bridge.ensure_maxife_repo(missing, auto_clone=False)

    @SKIP_NO_MAXIFE
    def test_load_maxife_modules_caches_and_exposes_47_classes(self) -> None:
        m1 = maxife_bridge.load_maxife_modules(MAXIFE_DIR)
        m2 = maxife_bridge.load_maxife_modules(MAXIFE_DIR)
        self.assertIs(m1, m2)
        self.assertEqual(len(m1.instruction_classes), 47)
        self.assertEqual(len(m1.prompt_templates), 15)


@SKIP_NO_MAXIFE
class TestRuleOnlyMultilingualScoring(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = maxife_bridge.MaXIFEEvaluator(
            MAXIFE_DIR, judge_mode="rule_only", seed=42, n_boot=200
        )

    def test_english_chinese_japanese_zulu_pass_and_fail(self) -> None:
        # Key 61 across all languages: ["marks:wrap_in_quotes", "marks:no_commas"]
        # Key 58 across all languages: ["keywords:frequency", "marks:replace_with_exclamations"]
        # Key 63 across all languages: ["format:ordered_list"] (n=3)
        cases = [
            (
                "english",
                61,
                '"Antibiotic resistance threatens global health and needs stronger regulation."',
                "Antibiotic resistance, threatens, global health.",
            ),
            (
                "english",
                58,
                (
                    "I think extraterrestrial life is possible! "
                    "Studying extraterrestrial life expands science! "
                    "Finding extraterrestrial life would be historic! "
                    "Searching for extraterrestrial life inspires humanity!"
                ),
                "I think space is big, very big.",
            ),
            (
                "chinese",
                61,
                '"世界卫生组织警告抗生素耐药性将引发全球健康危机并建议加强管控。"',
                "世界卫生组织警告，抗生素耐药性，将引发危机。",
            ),
            (
                "chinese",
                58,
                "外星生命可能存在！探索外星生命很有意义！发现外星生命将改变历史！研究外星生命令人兴奋！",
                "宇宙很大，没有外星。",
            ),
            (
                "japanese",
                61,
                '"世界保健機関は抗生物質耐性の危険性を警告し各国に対策の強化を推奨しています。"',
                "世界保健機関は、抗生物質耐性の、危険性を警告しています。",
            ),
            (
                "japanese",
                63,
                "1. オンライン消費の拡大\n2. 持続可能な包装の需要\n3. 環境配慮による競争",
                "オンラインショッピングが拡大しています。",
            ),
            (
                "zulu",
                61,
                '"Inhlangano Yezempilo ixwayisa ngokumelana namagciwane futhi incoma ukulawulwa okuqinile."',
                "Inhlangano Yezempilo, ixwayisa, ngokumelana namagciwane.",
            ),
            (
                "zulu",
                58,
                (
                    "Ngikholelwa ukuthi impilo engaphandle komhlaba ikhona! "
                    "Ukucwaninga impilo engaphandle komhlaba kubalulekile! "
                    "Ukuthola impilo engaphandle komhlaba kuzoshintsha umlando! "
                    "Sizoqhubeka sibheka impilo engaphandle komhlaba!"
                ),
                "Umhlaba mkhulu, futhi muhle.",
            ),
        ]

        for split_name, key, good_resp, bad_resp in cases:
            with self.subTest(split=split_name, key=key):
                row = _load_row_by_key(split_name, key)

                good_row = dict(row, response=good_resp)
                good_res = self.evaluator.evaluate_row(good_row, split_name=split_name)
                self.assertTrue(good_res["evaluated"])
                self.assertEqual(good_res["prompt_strict"], 1.0)
                self.assertAlmostEqual(good_res["prompt_loose"], 1.0, places=6)
                for item in good_res["instruction_scores"]:
                    self.assertFalse(item["skipped_model_based"])
                    self.assertAlmostEqual(item["score"], 1.0, places=6)

                bad_row = dict(row, response=bad_resp)
                bad_res = self.evaluator.evaluate_row(bad_row, split_name=split_name)
                self.assertTrue(bad_res["evaluated"])
                self.assertEqual(bad_res["prompt_strict"], 0.0)
                self.assertLess(bad_res["prompt_loose"], 0.5)

    def test_model_based_instructions_cleanly_skipped_in_rule_only_mode(self) -> None:
        # Combine 1 perfect rule-based prompt (key 61) with 2 pure model-based prompts
        # covering all 4 model categories: style:, tone:, content:, language_switch:
        rule_row = dict(
            _load_row_by_key("english", 61),
            response='"Antibiotic resistance requires urgent global coordination."',
        )
        model_row_1 = dict(_load_row_by_key("english", 1001), response="Plain short answer.")
        model_row_2 = dict(_load_row_by_key("english", 1002), response="Another plain answer.")

        res = self.evaluator.evaluate_records(
            [rule_row, model_row_1, model_row_2], split_name="english"
        )

        # Rule-only scores MUST be computed strictly over the 2 evaluated rule constraints (=1.0)
        # and NOT dragged down to 0.0 by the 6 skipped model-based constraints.
        self.assertEqual(res["num_prompts_total"], 3)
        self.assertEqual(res["num_prompts_evaluated"], 1)
        self.assertEqual(res["num_prompts_skipped_all_model_based"], 2)
        self.assertEqual(res["num_constraints_total"], 8)
        self.assertEqual(res["num_constraints_evaluated"], 2)
        self.assertEqual(res["num_constraints_skipped_model_based"], 6)
        self.assertAlmostEqual(res["instruction_strict_score"], 1.0, places=6)
        self.assertAlmostEqual(res["instruction_loose_score"], 1.0, places=6)
        self.assertAlmostEqual(res["prompt_strict_accuracy"], 1.0, places=6)
        self.assertAlmostEqual(res["prompt_loose_score"], 1.0, places=6)

        for cat in ("style", "tone", "content", "language_switch"):
            self.assertEqual(res["category_scores"][cat]["count"], 0)
            self.assertGreater(res["category_scores"][cat]["skipped_count"], 0)
            self.assertIsNone(res["category_scores"][cat]["strict"])
            self.assertIsNone(res["category_scores"][cat]["loose"])

        # Per-row check confirms skipped_model_based=True and score=None
        detail_1001 = self.evaluator.evaluate_row(model_row_1, split_name="english")
        self.assertFalse(detail_1001["evaluated"])
        self.assertIsNone(detail_1001["prompt_strict"])
        self.assertIsNone(detail_1001["prompt_loose"])
        for item in detail_1001["instruction_scores"]:
            self.assertTrue(item["skipped_model_based"])
            self.assertIsNone(item["score"])

    def test_defensive_error_isolation(self) -> None:
        broken_row = {
            "key": 99999,
            "language": "en",
            "prompt": "Broken constraint test",
            "instruction_id": ["unknown:constraint", "marks:no_commas"],
            "kwargs": [{}, {}],
            "response": "Clean response without commas.",
        }
        res = self.evaluator.evaluate_records([broken_row], split_name="english")
        self.assertEqual(res["num_evaluator_errors"], 1)
        self.assertEqual(res["num_constraints_evaluated"], 2)
        self.assertAlmostEqual(res["instruction_loose_score"], 0.5, places=6)
        self.assertAlmostEqual(res["instruction_strict_score"], 0.5, places=6)
        self.assertAlmostEqual(res["prompt_strict_accuracy"], 0.0, places=6)


class TestJudgeParsingAndModes(unittest.TestCase):
    def test_parse_judge_score_valid_and_invalid(self) -> None:
        valid_cases = [
            ("1", 1.0),
            ("1.0", 1.0),
            (" 1.00 ", 1.0),
            ("0.7", 0.7),
            ("0", 0.0),
            ("0.0", 0.0),
            ("Score: 0.7", 0.7),
            ("Score: 1.0.", 1.0),
            ("**0.7**", 0.7),
            ("0.7 / 1.0", 0.7),
            ("Reasoning...\n1", 1.0),
            (0.7, 0.7),
            (1, 1.0),
        ]
        for raw, expected in valid_cases:
            with self.subTest(raw=raw):
                score, is_valid = maxife_bridge.parse_judge_score_with_status(raw)
                self.assertTrue(is_valid)
                self.assertAlmostEqual(score, expected, places=6)
                self.assertAlmostEqual(maxife_bridge.parse_judge_score(raw), expected, places=6)

        invalid_cases = [
            "",
            "   ",
            None,
            "invalid",
            "0.5",
            "-1",
            "2",
            "Score: 0.8",
            "N/A",
            "Rubric allows 0, 0.7, or 1.",
        ]
        for raw in invalid_cases:
            with self.subTest(raw=raw):
                score, is_valid = maxife_bridge.parse_judge_score_with_status(raw)
                self.assertFalse(is_valid)
                self.assertEqual(score, 0.0)
                self.assertEqual(maxife_bridge.parse_judge_score(raw), 0.0)

    @SKIP_NO_MAXIFE
    def test_local_judge_mode_with_batched_callback(self) -> None:
        model_row = dict(_load_row_by_key("english", 1001), response="A witty technical response.")
        # key 1001 has 3 model constraints: style:technical, tone:humorous, content:jokes
        captured_tasks = []

        def fake_judge_batch(tasks):
            captured_tasks.extend(tasks)
            return ["1.0", "Score: 0.7", "not-a-number"]

        ev = maxife_bridge.MaXIFEEvaluator(
            MAXIFE_DIR,
            judge_mode="local_judge",
            judge_model="mock/judge",
            judge_batch_fn=fake_judge_batch,
            n_boot=50,
            seed=7,
        )
        res = ev.evaluate_records([model_row], split_name="english")
        self.assertEqual(len(captured_tasks), 3)
        self.assertIn("professional technical", captured_tasks[0]["user_prompt"].lower())
        self.assertEqual(captured_tasks[0]["system_prompt"], maxife_bridge.OFFICIAL_JUDGE_SYSTEM_PROMPT)
        self.assertEqual(res["num_constraints_evaluated"], 3)
        self.assertEqual(res["num_constraints_skipped_model_based"], 0)
        self.assertEqual(res["num_judge_parse_warnings"], 1)
        self.assertAlmostEqual(res["instruction_loose_score"], (1.0 + 0.7 + 0.0) / 3.0, places=5)
        self.assertAlmostEqual(res["instruction_strict_score"], 1.0 / 3.0, places=5)
        self.assertAlmostEqual(res["prompt_strict_accuracy"], 0.0, places=5)

    @SKIP_NO_MAXIFE
    def test_openai_api_mode_requires_env_var(self) -> None:
        model_row = dict(_load_row_by_key("english", 1001), response="Test response.")
        ev = maxife_bridge.MaXIFEEvaluator(
            MAXIFE_DIR,
            judge_mode="openai_api",
            api_key_env="MAXIFE_TEST_MISSING_API_KEY",
        )
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAXIFE_TEST_MISSING_API_KEY", None)
            with self.assertRaises(EnvironmentError):
                ev.evaluate_records([model_row], split_name="english")


@SKIP_NO_MAXIFE
class TestDirectoryEvaluationAndAggregations(unittest.TestCase):
    def test_evaluate_directory_outputs_and_macro_averages(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            gen_dir = Path(tmpdir) / "generations"
            out_dir = Path(tmpdir) / "eval_out"
            gen_dir.mkdir()

            # Build 6 splits spanning High/Mid/Low, Seen/Unseen, Monolingual/Cross-lingual:
            # Using real key 61 (marks:wrap_in_quotes, marks:no_commas) and key 67 (marks:no_commas)
            # english (high, seen, mono): 2/2 prompts strict (1.0)
            # chinese (high, seen, mono): 1/2 prompts strict (0.5)
            # hindi (mid, seen, mono): 2/2 prompts strict (1.0)
            # zulu (low, seen, mono): 0/2 prompts strict (0.0)
            # armenian (low, unseen, mono): 1/2 prompts strict (0.5)
            # english_to_zulu (low, seen, cross): 2/2 prompts strict (1.0)
            split_configs = {
                "english": (
                    '"No commas here and wrapped."',
                    "No commas in second response.",
                ),
                "chinese": (
                    '"没有逗号并且有双引号。"',
                    "这里，有逗号，失败了。",
                ),
                "hindi": (
                    '"यह उत्तर बिना अल्पविराम के है।"',
                    "यह दूसरा उत्तर भी साफ है।",
                ),
                "zulu": (
                    "Lapha, kukhona, izinqaba.",
                    "Futhi, lapha, kukhona izinqaba.",
                ),
                "armenian": (
                    "«Այս պատասխանը ճիշտ է։»",
                    "Այստեղ, ստորակետ, կա։",
                ),
                "english_to_zulu": (
                    '"Impendulo ehlanzekile engenazinqaba."',
                    "Impendulo yesibili ayinazinqaba.",
                ),
            }

            for split, (resp_61, resp_67) in split_configs.items():
                r61 = dict(_load_row_by_key(split, 61), response=resp_61)
                r67 = dict(_load_row_by_key(split, 67), response=resp_67)
                # Also include a pure model-based row (key 1001) to ensure clean skipping
                r1001 = dict(_load_row_by_key(split, 1001), response="Skipped in rule_only.")
                write_jsonl(gen_dir / f"{split}.jsonl", [r61, r67, r1001])

            summary = maxife_bridge.main(
                [
                    "--maxife-dir",
                    str(MAXIFE_DIR),
                    "--generations-dir",
                    str(gen_dir),
                    "--output-dir",
                    str(out_dir),
                    "--languages",
                    "english",
                    "chinese",
                    "hindi",
                    "zulu",
                    "armenian",
                    "english_to_zulu",
                    "--judge-mode",
                    "rule_only",
                    "--seed",
                    "123",
                    "--n-boot",
                    "200",
                ]
            )

            # Verify output artifacts exist
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertTrue((out_dir / "summary.csv").is_file())
            self.assertTrue((out_dir / "summary.md").is_file())
            for split in split_configs:
                details_path = out_dir / f"{split}_details.jsonl"
                self.assertTrue(details_path.is_file())
                details = read_jsonl(details_path)
                self.assertEqual(len(details), 3)
                self.assertIn("prompt_strict", details[0])
                self.assertIn("prompt_loose", details[0])
                self.assertIn("instruction_scores", details[0])

            # Verify all 11 categories & 47 subcategories present
            en_res = summary["splits"]["english"]
            self.assertEqual(set(en_res["category_scores"].keys()), set(ALL_11_CATEGORIES))
            self.assertEqual(len(en_res["subcategory_scores"]), 47)

            # Verify bootstrap CI structure and bounds
            for metric in (
                "instruction_strict_score",
                "instruction_loose_score",
                "prompt_strict_accuracy",
            ):
                ci = en_res["bootstrap_ci_95"][metric]
                self.assertLessEqual(ci["low"], ci["high"])
                self.assertGreaterEqual(ci["low"], 0.0)
                self.assertLessEqual(ci["high"], 1.0)
                self.assertEqual(ci["n_boot"], 200)

            # Verify reproducibility with identical seed
            ev_repeat = maxife_bridge.MaXIFEEvaluator(
                MAXIFE_DIR, judge_mode="rule_only", seed=123, n_boot=200
            )
            repeat_ch = ev_repeat.evaluate_split(gen_dir / "chinese.jsonl", split_name="chinese")
            self.assertEqual(
                repeat_ch["bootstrap_ci_95"],
                summary["splits"]["chinese"]["bootstrap_ci_95"],
            )

            # Verify High/Mid/Low macro-averages on prompt_strict_accuracy:
            # High: (english 1.0 + chinese 0.5) / 2 = 0.75
            # Mid:  (hindi 1.0) / 1 = 1.0
            # Low:  (zulu 0.0 + armenian 0.5 + english_to_zulu 1.0) / 3 = 0.5
            agg = summary["aggregates"]
            self.assertAlmostEqual(
                agg["by_resource_tier"]["high"]["prompt_strict_accuracy"], 0.75, places=5
            )
            self.assertAlmostEqual(
                agg["by_resource_tier"]["mid"]["prompt_strict_accuracy"], 1.0, places=5
            )
            self.assertAlmostEqual(
                agg["by_resource_tier"]["low"]["prompt_strict_accuracy"], 0.5, places=5
            )

            # Seen vs Unseen:
            # Seen: english(1.0), chinese(0.5), hindi(1.0), zulu(0.0), english_to_zulu(1.0) => 3.5/5 = 0.7
            # Unseen: armenian(0.5) => 0.5
            self.assertAlmostEqual(
                agg["by_aya_exposure"]["seen_in_aya"]["prompt_strict_accuracy"], 0.7, places=5
            )
            self.assertAlmostEqual(
                agg["by_aya_exposure"]["unseen_zero_shot"]["prompt_strict_accuracy"], 0.5, places=5
            )

            # Monolingual vs Cross-lingual:
            # Mono: (1.0 + 0.5 + 1.0 + 0.0 + 0.5) / 5 = 0.6
            # Cross: 1.0
            self.assertAlmostEqual(
                agg["by_transfer_mode"]["monolingual"]["prompt_strict_accuracy"], 0.6, places=5
            )
            self.assertAlmostEqual(
                agg["by_transfer_mode"]["cross_lingual"]["prompt_strict_accuracy"], 1.0, places=5
            )

            # Verify CSV parses cleanly and includes both split and aggregate rows
            with open(out_dir / "summary.csv", "r", encoding="utf-8") as fp:
                csv_rows = list(csv.DictReader(fp))
            row_types = {r["row_type"] for r in csv_rows}
            self.assertEqual(row_types, {"split", "aggregate"})

            # Verify Markdown contains key headings
            md_text = (out_dir / "summary.md").read_text(encoding="utf-8")
            self.assertIn("Macro-Average Aggregates", md_text)
            self.assertIn("Per-Split Results", md_text)
            self.assertIn("english_to_zulu", md_text)

            # Verify top-level compatibility keys for downstream analysis.py
            loaded_json = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertIn("overall", loaded_json)
            self.assertIn("per_split", loaded_json)
            self.assertIn("resource_tiers", loaded_json)
            self.assertIn("transfer_splits", loaded_json)
            self.assertIn("split_types", loaded_json)
            self.assertIn("unseen_transfer", loaded_json["transfer_splits"])


class TestGeneratePurePythonHelpers(unittest.TestCase):
    def test_gpu_profile_generation_and_training_defaults(self) -> None:
        torch = mock.Mock()
        torch.cuda.is_available.return_value = True
        with mock.patch.dict(sys.modules, {"torch": torch}):
            for name, gb, gen, train, accum in [
                ("T4", 16, 8, 1, 32), ("L4", 20, 32, 2, 16), ("A100", 38, 64, 4, 8)
            ]:
                with self.subTest(name=name):
                    props = torch.cuda.get_device_properties.return_value
                    props.name = name
                    props.total_memory = gb * 1024 ** 3
                    profile = detect_gpu_profile()
                    self.assertEqual(profile["recommended_gen_batch_size"], gen)
                    self.assertEqual(profile["recommended_train_batch_size"], train)
                    self.assertEqual(profile["recommended_grad_accum"], accum)

    def test_progress_fallback_is_periodic_and_flushes_final_count(self) -> None:
        stream = io.StringIO()
        with mock.patch.dict(sys.modules, {"tqdm": None}), redirect_stdout(stream), \
                mock.patch.object(stream, "flush") as flush, \
                mock.patch("maxife_lab.config.time.perf_counter", side_effect=[0, 0.1, 2, 2.1]):
            with ProgressReporter(4, "[english]") as progress:
                progress.update(1, tokens=20)
                progress.update(1, tokens=10)
                progress.update(2, tokens=10)
            self.assertEqual(flush.call_count, 2)
        lines = stream.getvalue().splitlines()
        self.assertIn("[english] 2/4 | 1.00 prompts/s | 15.0 tok/s | ETA 00:02", lines[0])
        self.assertIn("[english] 4/4", lines[1])
        self.assertIn("ETA 00:00", lines[1])

    def test_sort_by_length_is_stable_and_preserves_rows(self) -> None:
        rows = [
            {"key": 1, "prompt": "long"}, {"key": 2, "prompt": "中文"},
            {"key": 3}, {"key": 4, "prompt": "hi"}, {"key": 5, "prompt": ""},
        ]
        sorted_rows = generate.sort_rows_by_prompt_length(rows)
        self.assertEqual([r["key"] for r in sorted_rows], [3, 5, 2, 4, 1])
        self.assertEqual([r["key"] for r in rows], [1, 2, 3, 4, 5])
        self.assertCountEqual(sorted_rows, rows)

    def test_oom_retries_same_rows_and_keeps_smaller_batches(self) -> None:
        class FakeCudaOOM(RuntimeError):
            pass

        rows = [{"key": i} for i in range(11)]
        attempts = []
        empty_cache = mock.Mock()

        def generate_batch(batch):
            attempts.append((batch[0]["key"], len(batch)))
            if len(batch) > 2:
                raise FakeCudaOOM
            return list(batch)

        with self.assertLogs(generate.logger, "WARNING"):
            batches = list(generate.iter_batches_with_oom_retry(
                rows, 8, generate_batch, oom_error=FakeCudaOOM, empty_cache=empty_cache
            ))
        self.assertEqual(attempts[:3], [(0, 8), (0, 4), (0, 2)])
        self.assertEqual(empty_cache.call_count, 2)
        self.assertEqual([row for batch, _ in batches for row in batch], rows)
        self.assertTrue(all(limit == 2 for _, limit in batches))
        self.assertEqual(attempts[-1], (10, 1))

        for error in (FakeCudaOOM, ValueError):
            with self.subTest(error=error), self.assertRaises(error):
                list(generate.iter_batches_with_oom_retry(
                    rows[:1], 1, mock.Mock(side_effect=error),
                    oom_error=FakeCudaOOM, empty_cache=empty_cache,
                ))
        self.assertEqual(empty_cache.call_count, 2)

    def test_hf_sdpa_fallback_only_for_unsupported_attention(self) -> None:
        torch, transformers = mock.Mock(), mock.Mock()
        load = transformers.AutoModelForCausalLM.from_pretrained
        kwargs = dict(model_name="mock", adapter_path=None, merge_adapter=False,
                      dtype_name="float16", use_4bit=False)
        with mock.patch.dict(sys.modules, {"torch": torch, "transformers": transformers}):
            load.side_effect = [TypeError("unexpected keyword 'attn_implementation'"), mock.Mock()]
            with self.assertLogs(generate.logger, "WARNING"):
                generate._load_hf_model_and_tokenizer(**kwargs)
            self.assertEqual(load.call_args_list[0].kwargs["attn_implementation"], "sdpa")
            self.assertNotIn("attn_implementation", load.call_args_list[1].kwargs)
            load.side_effect = RuntimeError("CUDA out of memory")
            with self.assertRaisesRegex(RuntimeError, "out of memory"):
                generate._load_hf_model_and_tokenizer(**kwargs)
            self.assertEqual(load.call_count, 3)

    @SKIP_NO_MAXIFE
    def test_vllm_chunks_ignore_hf_batch_size_and_resume_after_each_write(self) -> None:
        torch, transformers, vllm = mock.Mock(), mock.Mock(), mock.Mock()
        torch.cuda.is_available.return_value = False
        request = mock.Mock(outputs=[mock.Mock(text="answer", token_ids=[1, 2])])
        with tempfile.TemporaryDirectory() as tmpdir, mock.patch.dict(
            sys.modules, {"torch": torch, "transformers": transformers, "vllm": vllm, "tqdm": None}
        ):
            out = Path(tmpdir) / "english.jsonl"
            rows = read_jsonl(MAXIFE_DIR / "data/input/english.jsonl")[:260]
            write_jsonl(out, rows[:1])
            chunks = []

            def fake_generate(prompts, sampling_params, **kwargs):
                chunks.append((len(prompts), len(read_jsonl(out))))
                return [request] * len(prompts)

            vllm.LLM.return_value.generate.side_effect = fake_generate
            args = generate.parse_args([
                "--backend", "vllm", "--batch-size", "2", "--output-dir", tmpdir, "--max-samples", "260",
            ])
            with redirect_stdout(io.StringIO()) as output:
                telemetry = generate._run_vllm_generation(
                    args, ["english"], MAXIFE_DIR, Path(tmpdir),
                    {"gpu_name": "mock", "vram_gb": 24}, args.batch_size, "float16",
                )
            self.assertEqual(chunks, [(128, 1), (128, 129), (3, 257)])
            self.assertEqual([r["key"] for r in read_jsonl(out)], [r["key"] for r in rows])
            self.assertEqual(telemetry["total_new_tokens"], 518)
            self.assertIn("[english] 128/259", output.getvalue())
            self.assertIn("[english] 259/259", output.getvalue())

    def test_cli_defaults_and_overrides(self) -> None:
        args = generate.parse_args(["--output-dir", "/tmp/out_test"])
        self.assertEqual(args.model_name, "Qwen/Qwen2.5-3B-Instruct")
        self.assertEqual(args.backend, "hf")
        self.assertIsNone(args.adapter_path)
        self.assertFalse(args.merge_adapter)
        self.assertEqual(args.max_new_tokens, 1024)
        self.assertEqual(args.temperature, 0.0)
        self.assertEqual(args.dtype, "auto")
        self.assertEqual(args.seed, 42)
        self.assertEqual(args.prompt_filter, "all")
        self.assertTrue(args.sort_by_length)
        self.assertEqual(args.vllm_chunk_size, 128)
        self.assertEqual(len(args.resolved_languages), 6)  # mvp6

        custom = generate.parse_args(
            [
                "--model-name",
                "Qwen/Qwen2.5-7B-Instruct",
                "--adapter-path",
                "/tmp/lora_ckpt",
                "--merge-adapter",
                "--backend",
                "vllm",
                "--output-dir",
                "/tmp/out_vllm",
                "--languages",
                "mvp8",
                "--max-samples",
                "50",
                "--batch-size",
                "16",
                "--no-sort-by-length",
                "--vllm-chunk-size",
                "256",
                "--rule-only-prompts",
                "--use-4bit",
                "--seed",
                "99",
            ]
        )
        self.assertEqual(custom.model_name, "Qwen/Qwen2.5-7B-Instruct")
        self.assertEqual(custom.adapter_path, "/tmp/lora_ckpt")
        self.assertTrue(custom.merge_adapter)
        self.assertEqual(custom.backend, "vllm")
        self.assertEqual(len(custom.resolved_languages), 8)
        self.assertEqual(custom.max_samples, 50)
        self.assertEqual(custom.batch_size, 16)
        self.assertFalse(custom.sort_by_length)
        self.assertEqual(custom.vllm_chunk_size, 256)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            generate.parse_args(["--output-dir", "/tmp/test", "--vllm-chunk-size", "0"])
        self.assertEqual(custom.prompt_filter, "has_rule")
        self.assertTrue(custom.use_4bit)
        self.assertEqual(custom.seed, 99)

        # Ensure CLI --help formatting succeeds cleanly for both modules
        self.assertIn("--model-name", generate.build_arg_parser().format_help())
        self.assertIn("--judge-mode", maxife_bridge.build_arg_parser().format_help())

    @SKIP_NO_MAXIFE
    def test_prompt_filtering_on_real_maxife_and_mixed_rows(self) -> None:
        en_rows = read_jsonl(MAXIFE_DIR / "data" / "input" / "english.jsonl")
        self.assertEqual(len(generate.filter_prompts(en_rows, "all")), 795)
        self.assertEqual(len(generate.filter_prompts(en_rows, "has_rule")), 555)
        self.assertEqual(len(generate.filter_prompts(en_rows, "pure_rule")), 555)
        self.assertEqual(len(generate.filter_prompts(en_rows, "pure_rule", max_samples=25)), 25)

        # Synthetic mixed row verifies has_rule vs pure_rule distinction
        mixed_row = {
            "key": 77777,
            "instruction_id": ["marks:no_commas", "style:official"],
            "kwargs": [{}, {}],
        }
        pure_model_row = {
            "key": 77778,
            "instruction_id": ["style:official"],
            "kwargs": [{}],
        }
        pure_rule_row = {
            "key": 77779,
            "instruction_id": ["marks:no_commas"],
            "kwargs": [{}],
        }
        sample = [mixed_row, pure_model_row, pure_rule_row]
        self.assertEqual([r["key"] for r in generate.filter_prompts(sample, "all")], [77777, 77778, 77779])
        self.assertEqual([r["key"] for r in generate.filter_prompts(sample, "has_rule")], [77777, 77779])
        self.assertEqual([r["key"] for r in generate.filter_prompts(sample, "pure_rule")], [77779])

    def test_crash_proof_resume_and_corrupted_tail_recovery(self) -> None:
        rows = [
            {"key": 58, "prompt": "p1"},
            {"key": 61, "prompt": "p2"},
            {"key": 63, "prompt": "p3"},
            {"key": 64, "prompt": "p4"},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "english.jsonl"

            # 1. Non-existent file -> nothing completed, all pending
            self.assertEqual(generate.load_completed_keys(out_path), set())
            self.assertEqual(
                [r["key"] for r in generate.select_pending_rows(rows, set())],
                [58, 61, 63, 64],
            )

            # 2. Two valid rows + a simulated truncated crash line without newline
            out_path.write_text(
                json.dumps({"key": 58, "response": "ok1"})
                + "\n"
                + json.dumps({"key": 61, "response": "ok2"})
                + "\n"
                + '{"key": 63, "response": "trun',
                encoding="utf-8",
            )

            completed = generate.load_completed_keys(out_path)
            self.assertEqual(completed, {"58", "61"})
            pending = generate.select_pending_rows(rows, completed)
            self.assertEqual([r["key"] for r in pending], [63, 64])

            # 3. Repair utility drops corrupt tail and guarantees clean newline boundary
            repaired_keys, dropped = generate.repair_jsonl_if_corrupted(out_path)
            self.assertEqual(repaired_keys, {"58", "61"})
            self.assertEqual(dropped, 1)
            self.assertTrue(out_path.read_bytes().endswith(b"\n"))
            self.assertEqual(len(read_jsonl(out_path)), 2)


if __name__ == "__main__":
    unittest.main()
