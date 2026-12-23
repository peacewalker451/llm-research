"""Pure-stdlib unit tests for train_lora, analysis, and the Colab Pro+ notebook."""

from __future__ import annotations

import ast
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List

from maxife_lab import analysis, generate, train_lora

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "Colab_ProPlus_MaXIFE_LoRA_QLSelect.ipynb"


class TestTrainLoraUtilities(unittest.TestCase):
    def test_build_arg_parser_defaults_and_overrides(self) -> None:
        parser = train_lora.build_arg_parser()
        args = parser.parse_args(
            [
                "--pool-file",
                "/tmp/pool.jsonl",
                "--output-dir",
                "/tmp/out",
            ]
        )
        self.assertEqual(args.model_name, "Qwen/Qwen2.5-3B-Instruct")
        self.assertIsNone(args.indices_file)
        self.assertAlmostEqual(args.val_ratio, 0.05)
        self.assertEqual(args.max_length, 1536)
        self.assertEqual(args.lora_r, 16)
        self.assertEqual(args.lora_alpha, 32)
        self.assertAlmostEqual(args.lora_dropout, 0.05)
        self.assertEqual(args.target_modules, "all-linear")
        self.assertAlmostEqual(args.epochs, 2.0)
        self.assertEqual(args.max_steps, -1)
        self.assertAlmostEqual(args.lr, 2e-4)
        self.assertAlmostEqual(args.warmup_ratio, 0.05)
        self.assertAlmostEqual(args.weight_decay, 0.01)
        self.assertEqual(args.batch_size, 0)
        self.assertEqual(args.grad_accum, 0)
        self.assertEqual(args.dtype, "auto")
        self.assertFalse(args.use_4bit)
        self.assertTrue(args.gradient_checkpointing)
        self.assertEqual(args.resume_from_checkpoint, "auto")
        self.assertEqual(args.seed, 42)

        custom = parser.parse_args(
            [
                "--model-name",
                "Qwen/Qwen2.5-7B-Instruct",
                "--pool-file",
                "/tmp/pool.jsonl",
                "--indices-file",
                "/tmp/sel.json",
                "--output-dir",
                "/tmp/out7b",
                "--use-4bit",
                "--no-gradient-checkpointing",
                "--dtype",
                "bfloat16",
                "--target-modules",
                "q_proj,k_proj,v_proj,o_proj",
                "--max-steps",
                "250",
                "--seed",
                "7",
            ]
        )
        self.assertTrue(custom.use_4bit)
        self.assertFalse(custom.gradient_checkpointing)
        self.assertEqual(custom.dtype, "bfloat16")
        self.assertEqual(
            train_lora.parse_target_modules(custom.target_modules),
            ["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        self.assertEqual(custom.max_steps, 250)
        self.assertEqual(custom.seed, 7)

    def test_filter_kwargs_for_callable_aliases_and_filtering(self) -> None:
        def legacy_training_args(output_dir: str, evaluation_strategy: str = "no", lr: float = 1e-4) -> None:
            pass

        def modern_training_args(output_dir: str, eval_strategy: str = "no") -> None:
            pass

        def legacy_trainer(model: Any, tokenizer: Any = None) -> None:
            pass

        def flexible_fn(dtype: Any = None, **kwargs: Any) -> None:
            pass

        raw = {
            "output_dir": "/tmp/x",
            "eval_strategy": "epoch",
            "nonexistent_flag": 123,
        }
        mapped_legacy = train_lora.filter_kwargs_for_callable(
            legacy_training_args,
            raw,
            aliases={"eval_strategy": ("evaluation_strategy",)},
        )
        self.assertEqual(
            mapped_legacy,
            {"output_dir": "/tmp/x", "evaluation_strategy": "epoch"},
        )

        mapped_modern = train_lora.filter_kwargs_for_callable(
            modern_training_args,
            raw,
            aliases={"eval_strategy": ("evaluation_strategy",)},
        )
        self.assertEqual(
            mapped_modern,
            {"output_dir": "/tmp/x", "eval_strategy": "epoch"},
        )

        mapped_trainer = train_lora.filter_kwargs_for_callable(
            legacy_trainer,
            {"model": "m", "processing_class": "tok", "unused": True},
            aliases={"processing_class": ("tokenizer",)},
        )
        self.assertEqual(mapped_trainer, {"model": "m", "tokenizer": "tok"})

        mapped_var_kw = train_lora.filter_kwargs_for_callable(
            flexible_fn,
            {"torch_dtype": "bf16", "device_map": "auto"},
            aliases={"torch_dtype": ("dtype",)},
        )
        self.assertEqual(mapped_var_kw, {"dtype": "bf16", "device_map": "auto"})

    def test_resolve_from_pretrained_dtype_kwarg(self) -> None:
        class ModernModel:
            @classmethod
            def from_pretrained(cls, name: str, dtype: Any = None) -> None:
                pass

        class LegacyModel:
            @classmethod
            def from_pretrained(cls, name: str, torch_dtype: Any = None) -> None:
                pass

        self.assertEqual(
            train_lora.resolve_from_pretrained_dtype_kwarg(ModernModel, "bf16"),
            {"dtype": "bf16"},
        )
        self.assertEqual(
            train_lora.resolve_from_pretrained_dtype_kwarg(LegacyModel, "bf16"),
            {"torch_dtype": "bf16"},
        )

    def test_load_selected_records_split_and_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool_path = root / "candidate_pool.jsonl"
            rows = [
                {"id": f"s{i}", "language": "english" if i % 2 == 0 else "zulu", "prompt": f"p{i}", "response": f"r{i}"}
                for i in range(20)
            ]
            with open(pool_path, "w", encoding="utf-8") as fp:
                for row in rows:
                    fp.write(json.dumps(row) + "\n")

            idx_path = root / "selected_indices.json"
            idx_path.write_text(
                json.dumps(
                    {
                        "selected_indices": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                        "selected_ids": [f"s{i}" for i in range(10)],
                        "method": "ql_select",
                        "ablation": None,
                        "budget_fraction": 0.5,
                        "budget_tokens": 5000,
                        "actual_selected_tokens": 4950,
                        "selection_seconds": 1.25,
                    }
                ),
                encoding="utf-8",
            )

            selected, meta = train_lora.load_selected_records(pool_path, idx_path)
            self.assertEqual(len(selected), 10)
            self.assertEqual(meta["method"], "ql_select")
            self.assertAlmostEqual(meta["budget_fraction"], 0.5)

            tr, va = train_lora.stratified_train_val_split(selected, val_ratio=0.2, seed=42)
            self.assertEqual(len(tr) + len(va), 10)
            self.assertGreaterEqual(len(va), 2)
            self.assertEqual({r["language"] for r in va}, {"english", "zulu"})

            ckpt_root = root / "ckpts"
            (ckpt_root / "checkpoint-50").mkdir(parents=True)
            (ckpt_root / "checkpoint-120").mkdir(parents=True)
            (ckpt_root / "checkpoint-80").mkdir(parents=True)
            self.assertEqual(
                train_lora.resolve_resume_checkpoint("auto", ckpt_root),
                str(ckpt_root / "checkpoint-120"),
            )
            self.assertIsNone(train_lora.resolve_resume_checkpoint("none", ckpt_root))

    def test_resolve_training_hyperparams(self) -> None:
        parser = train_lora.build_arg_parser()
        args = parser.parse_args(["--pool-file", "/tmp/p.jsonl", "--output-dir", "/tmp/o"])
        l4_profile = {
            "cuda_available": True,
            "recommended_dtype": "bfloat16",
            "recommended_train_batch_size": 2,
            "recommended_grad_accum": 16,
        }
        hp = train_lora.resolve_training_hyperparams(args, l4_profile)
        self.assertEqual(hp["batch_size"], 2)
        self.assertEqual(hp["grad_accum"], 16)
        self.assertEqual(hp["effective_batch_size"], 32)
        self.assertEqual(hp["dtype"], "bfloat16")
        self.assertTrue(hp["bf16"])
        self.assertFalse(hp["fp16"])


class TestAnalysisModule(unittest.TestCase):
    def test_paired_bootstrap_significance_and_null(self) -> None:
        rng = random.Random(123)
        scores_a = [0.40 + rng.uniform(-0.05, 0.05) for _ in range(120)]
        scores_b = [a + 0.14 + rng.uniform(-0.03, 0.03) for a in scores_a]

        sig = analysis.paired_bootstrap_test(scores_a, scores_b, n_boot=1000, seed=42)
        self.assertEqual(sig["n"], 120)
        self.assertGreater(sig["mean_diff"], 0.10)
        self.assertGreater(sig["ci_low"], 0.0)
        self.assertLess(sig["p_value"], 0.05)
        self.assertTrue(sig["significant_05"])

        # Identical scores should yield high p-value (> 0.2)
        ident = analysis.paired_bootstrap_test(scores_a, list(scores_a), n_boot=1000, seed=42)
        self.assertAlmostEqual(ident["mean_diff"], 0.0)
        self.assertGreater(ident["p_value"], 0.2)
        self.assertFalse(ident["significant_05"])

        # Zero-mean symmetric noise should yield high p-value (> 0.2)
        noisy_b = [
            a + (0.04 if i % 2 == 0 else -0.04)
            for i, a in enumerate(scores_a)
        ]
        null_res = analysis.paired_bootstrap_test(scores_a, noisy_b, n_boot=1000, seed=42)
        self.assertAlmostEqual(null_res["mean_diff"], 0.0, places=9)
        self.assertGreater(null_res["p_value"], 0.2)
        self.assertFalse(null_res["significant_05"])

        # Dict alignment on common keys
        map_a = {"k1": 0.2, "k2": 0.3, "k3": 0.4, "only_a": 0.9}
        map_b = {"k1": 0.5, "k2": 0.6, "k3": 0.7, "only_b": 0.1}
        mapped = analysis.paired_bootstrap_test(map_a, map_b, n_boot=500, seed=7)
        self.assertEqual(mapped["n"], 3)
        self.assertAlmostEqual(mapped["mean_diff"], 0.3, places=6)

    def test_compute_pareto_frontier(self) -> None:
        points = [
            {"name": "base", "strict_score": 0.50, "total_gpu_seconds": 0.0},
            {"name": "random_0.125", "strict_score": 0.54, "total_gpu_seconds": 300.0},
            {"name": "ql_0.125", "strict_score": 0.61, "total_gpu_seconds": 280.0},
            {"name": "dominated_slow", "strict_score": 0.58, "total_gpu_seconds": 400.0},
            {"name": "full_pool", "strict_score": 0.63, "total_gpu_seconds": 1800.0},
        ]
        frontier = analysis.compute_pareto_frontier(
            points,
            quality_key="strict_score",
            cost_key="total_gpu_seconds",
        )
        names = [pt["name"] for pt in frontier]
        self.assertEqual(names, ["base", "ql_0.125", "full_pool"])

    def _write_synthetic_run(
        self,
        run_dir: Path,
        run_name: str,
        strict_base: float,
        train_metrics: Dict[str, Any] | None,
        per_prompt_offset: float,
    ) -> Path:
        eval_dir = run_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        summary = {
            "run_name": run_name,
            "judge_mode": "rule_only",
            "overall": {
                "instruction_strict_score": strict_base,
                "instruction_loose_score": strict_base + 0.08,
                "prompt_strict_accuracy": strict_base - 0.10,
                "prompt_loose_score": strict_base + 0.06,
            },
            "categories": {
                "keywords": {"strict": strict_base + 0.05, "loose": strict_base + 0.10, "count": 40},
                "length": {"strict": strict_base - 0.12, "loose": strict_base - 0.04, "count": 30},
                "marks": {"strict": strict_base - 0.18, "loose": strict_base - 0.09, "count": 25},
            },
            "per_split": {
                "english": {"instruction_strict_score": strict_base + 0.10},
                "hindi": {"instruction_strict_score": strict_base},
                "zulu": {"instruction_strict_score": strict_base - 0.12},
                "armenian": {"instruction_strict_score": strict_base - 0.18},
                "english_to_zulu": {"instruction_strict_score": strict_base - 0.08},
            },
        }
        (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        rng = random.Random(99)
        for split in ("english", "zulu", "armenian"):
            rows: List[str] = []
            for i in range(40):
                base_val = max(0.0, min(1.0, 0.45 + per_prompt_offset + rng.uniform(-0.08, 0.08)))
                row = {
                    "key": f"{split}_{i}",
                    "language": split,
                    "prompt_strict": 1.0 if base_val >= 0.55 else 0.0,
                    "prompt_loose": 1.0 if base_val >= 0.45 else 0.0,
                    "instruction_scores": [{"strict": base_val, "loose": min(1.0, base_val + 0.1)}],
                }
                rows.append(json.dumps(row))
            (eval_dir / f"{split}_details.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

        if train_metrics is not None:
            (run_dir / "train_metrics.json").write_text(json.dumps(train_metrics, indent=2), encoding="utf-8")
        return eval_dir

    def test_multiseed_aggregation_tables_report_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            out_dir = root / "analysis_out"
            prep_path = root / "prep_telemetry.json"
            prep_path.write_text(
                json.dumps({"wall_clock_seconds": 120.0, "peak_vram_mb": 11200.0}),
                encoding="utf-8",
            )

            self._write_synthetic_run(
                runs_dir / "base_zero_shot",
                run_name="base_zero_shot",
                strict_base=0.50,
                train_metrics=None,
                per_prompt_offset=0.0,
            )

            for seed, s_val in ((42, 0.54), (7, 0.56)):
                self._write_synthetic_run(
                    runs_dir / f"random_quota_b0.125_seed{seed}",
                    run_name=f"random_quota_b0.125_seed{seed}",
                    strict_base=s_val,
                    train_metrics={
                        "method": "random_quota",
                        "budget_fraction": 0.125,
                        "seed": seed,
                        "total_prompt_and_response_tokens": 250000,
                        "total_supervised_assistant_tokens": 110000,
                        "wall_clock_seconds": 360.0,
                        "peak_vram_mb": 14500.0,
                    },
                    per_prompt_offset=0.04,
                )

            for seed, s_val in ((42, 0.63), (7, 0.65)):
                self._write_synthetic_run(
                    runs_dir / f"ql_select_b0.125_seed{seed}",
                    run_name=f"ql_select_b0.125_seed{seed}",
                    strict_base=s_val,
                    train_metrics={
                        "method": "ql_select",
                        "budget_fraction": 0.125,
                        "seed": seed,
                        "total_prompt_and_response_tokens": 249500,
                        "total_supervised_assistant_tokens": 112000,
                        "wall_clock_seconds": 340.0,
                        "peak_vram_mb": 14600.0,
                        "selection_metadata": {"selection_seconds": 18.0},
                    },
                    per_prompt_offset=0.15,
                )

            analysis.main(
                [
                    "--runs-dir",
                    str(runs_dir),
                    "--baseline-name",
                    "base_zero_shot",
                    "--prep-telemetry",
                    str(prep_path),
                    "--output-dir",
                    str(out_dir),
                    "--n-boot",
                    "500",
                    "--seed",
                    "42",
                ]
            )

            md_text = (out_dir / "comparison_table.md").read_text(encoding="utf-8")
            tex_text = (out_dir / "acl_table.tex").read_text(encoding="utf-8")
            rep_text = (out_dir / "professor_report.md").read_text(encoding="utf-8")
            summary_json = json.loads((out_dir / "analysis_summary.json").read_text(encoding="utf-8"))

            agg_by_key = {row["group_key"]: row for row in summary_json["aggregated_runs"]}
            self.assertIn("ql_select@0.125", agg_by_key)
            self.assertIn("random_quota@0.125", agg_by_key)
            self.assertEqual(agg_by_key["ql_select@0.125"]["num_seeds"], 2)
            self.assertAlmostEqual(agg_by_key["ql_select@0.125"]["strict_score_mean"], 0.64, places=5)
            self.assertGreater(agg_by_key["ql_select@0.125"]["strict_score_std"], 0.0)
            self.assertIsNotNone(agg_by_key["ql_select@0.125"]["unseen_score"])
            self.assertIsNotNone(agg_by_key["ql_select@0.125"]["cross_score"])
            self.assertTrue(agg_by_key["ql_select@0.125"]["is_pareto"])

            sig_ql = summary_json["significance"]["ql_select@0.125"]
            self.assertLess(sig_ql["p_value"], 0.05)

            self.assertIn("±", md_text)
            self.assertIn("Unseen (4)", md_text)
            self.assertIn("Pareto", md_text)

            self.assertIn("\\begin{tabular}", tex_text)
            self.assertIn("\\toprule", tex_text)
            self.assertIn("\\bottomrule", tex_text)
            self.assertIn("\\textbf{", tex_text)
            self.assertIn("$\\pm$", tex_text)

            self.assertIn("基线诊断", rep_text)
            self.assertIn("armenian", rep_text)
            self.assertIn("marks", rep_text)
            self.assertIn("Paired Bootstrap", rep_text)
            self.assertIn("Pareto", rep_text)
            self.assertIn("随机种子数不足", rep_text)

    def test_maxife_bridge_nested_summary_and_skipped_details_schema(self) -> None:
        """Verify analysis.py reads maxife_bridge.py's exact nested summary & details schema."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eval_dir = root / "base_mvp8" / "eval"
            eval_dir.mkdir(parents=True)
            nested_summary = {
                "judge_mode": "rule_only",
                "aggregates": {
                    "overall": {
                        "instruction_strict_score": 0.52,
                        "instruction_loose_score": 0.61,
                        "prompt_strict_accuracy": 0.41,
                        "prompt_loose_score": 0.59,
                    },
                    "by_resource_tier": {
                        "high": {"instruction_strict_score": 0.64},
                        "mid": {"instruction_strict_score": 0.51},
                        "low": {"instruction_strict_score": 0.38},
                    },
                    "by_aya_exposure": {
                        "seen_in_aya": {"instruction_strict_score": 0.56},
                        "unseen_zero_shot": {"instruction_strict_score": 0.34},
                    },
                    "by_transfer_mode": {
                        "monolingual": {"instruction_strict_score": 0.52},
                        "cross_lingual": {"instruction_strict_score": None},
                    },
                    "category_macro": {
                        "keywords": {"strict": 0.65, "loose": 0.72, "count": 50},
                        "marks": {"strict": 0.25, "loose": 0.35, "count": 30},
                    },
                },
                "splits": {
                    "english": {"instruction_strict_score": 0.68},
                    "armenian": {"instruction_strict_score": 0.34},
                },
            }
            (eval_dir / "summary.json").write_text(json.dumps(nested_summary), encoding="utf-8")

            # Details file with skipped_model_based constraints and unevaluated prompt
            detail_rows = [
                {
                    "key": "p0",
                    "language": "en",
                    "evaluated": True,
                    "prompt_strict": 1.0,
                    "prompt_loose": 1.0,
                    "instruction_scores": [
                        {"instruction_id": "keywords:banned", "score": 1.0, "strict": True, "skipped_model_based": False},
                        {"instruction_id": "style:poetic", "score": None, "strict": None, "skipped_model_based": True},
                    ],
                },
                {
                    "key": "p1",
                    "language": "en",
                    "evaluated": False,
                    "prompt_strict": None,
                    "prompt_loose": None,
                    "instruction_scores": [
                        {"instruction_id": "tone:humorous", "score": None, "strict": None, "skipped_model_based": True},
                    ],
                },
            ]
            (eval_dir / "english_details.jsonl").write_text(
                "\n".join(json.dumps(r) for r in detail_rows) + "\n",
                encoding="utf-8",
            )

            loaded = analysis.load_run_result("base_mvp8", eval_dir)
            self.assertAlmostEqual(loaded["strict_score"], 0.52)
            self.assertAlmostEqual(loaded["unseen_score"], 0.34)
            self.assertAlmostEqual(loaded["low_score"], 0.38)
            self.assertIn("marks", loaded["categories"])

            prompt_scores = analysis.load_prompt_scores(eval_dir, metric="instruction_strict")
            self.assertEqual(prompt_scores, {"english::p0": 1.0})


class TestColabNotebook(unittest.TestCase):
    def _code(self, number: int) -> str:
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        return next(
            "".join(cell["source"]) for cell in nb["cells"]
            if cell["cell_type"] == "code" and cell["id"].startswith(f"cell-{number}-")
        )

    def test_streaming_forwards_partial_lines_stderr_and_exit_code(self) -> None:
        func = next(
            node for node in ast.parse(self._code(1)).body
            if isinstance(node, ast.FunctionDef) and node.name == "run_streaming"
        )
        scope = {"os": os, "sys": sys, "subprocess": subprocess}
        exec(compile(ast.Module(body=[func], type_ignores=[]), "cell_1", "exec"), scope)
        with tempfile.TemporaryDirectory() as tmp:
            # The child only continues when its first progress update has reached the cell.
            ack = Path(tmp) / "ack"

            class CellOutput(io.StringIO):
                def flush(self):
                    if self.getvalue().endswith("\r进度"):
                        ack.touch()

            child = r"""
import os, sys, time
from pathlib import Path
assert os.environ["PYTHONUNBUFFERED"] == "1" and os.environ["TQDM_DISABLE"] == "0"
sys.stdout.write("\r进度")
deadline = time.monotonic() + 5
while not Path(sys.argv[1]).exists():
    if time.monotonic() > deadline:
        sys.exit(8)
    time.sleep(0.01)
sys.stderr.write("\r100%\n")
sys.stdout.write("done")
sys.exit(7)
"""
            with redirect_stdout(CellOutput()) as output, self.assertRaises(subprocess.CalledProcessError) as error:
                scope["run_streaming"]([sys.executable, "-c", child, str(ack)])
            self.assertEqual(error.exception.returncode, 7)
            self.assertEqual(output.getvalue().replace("\r\n", "\n"), "\r进度\r100%\ndone")

    def test_notebook_generates_capped_lora_then_fills_all_before_judging(self) -> None:
        calls = []

        def record_command(cmd):
            calls.append(cmd)
            if cmd[2] == "maxife_lab.maxife_bridge":
                out_dir = Path(cmd[cmd.index("--output-dir") + 1])
                (out_dir / "summary.json").write_text("{}", encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            scope = dict(
                DRIVE_WORK_DIR=root, MAXIFE_DIR=root, SELECTIONS_DIR=root / "selections",
                GPU_PROFILE={"recommended_gen_batch_size": 32}, INSTALL_VLLM=True,
                run_streaming=record_command, SELECTION_SEEDS=[42], POOL_FILE=root / "pool.jsonl",
            )
            exec(self._code(3).replace("MAX_SAMPLES = None", "MAX_SAMPLES = 100"), scope)
            baseline = generate.parse_args(calls[-2][3:])
            self.assertEqual(baseline.max_samples, 100)
            self.assertEqual(baseline.prompt_filter, "has_rule")
            self.assertIsNone(baseline.adapter_path)
            self.assertNotEqual(scope["RUNS_DIR"], root / "runs")

            selected = scope["SELECTIONS_DIR"] / "ql_select_b12p5pct_s42"
            selected.mkdir(parents=True)
            (selected / "selected_indices.json").touch()
            target_name = "ql_select_b12p5pct_seed42"
            target_dir = scope["RUNS_DIR"] / target_name
            adapter = target_dir / "final_adapter"
            adapter.mkdir(parents=True)
            (adapter / "adapter_config.json").touch()
            exec(self._code(6), scope)
            lora = generate.parse_args(calls[-2][3:])
            self.assertEqual(lora.backend, "vllm")
            self.assertEqual(lora.adapter_path, str(adapter))
            self.assertTrue(lora.merge_adapter)
            self.assertEqual(lora.prompt_filter, "has_rule")
            self.assertEqual(lora.max_samples, 100)
            self.assertEqual(lora.max_new_tokens, 768)

            (target_dir / "preds/gen_telemetry.json").write_text('{"seed": 7}', encoding="utf-8")
            judge_cell = self._code(8).replace("RUN_LOCAL_JUDGE = False", "RUN_LOCAL_JUDGE = True")
            exec(judge_cell.replace("TARGET_RUN_NAME = BASELINE_RUN_NAME", f"TARGET_RUN_NAME = {target_name!r}"), scope)
            self.assertEqual(calls[-2][2], "maxife_lab.generate")
            fill = generate.parse_args(calls[-2][3:])
            self.assertEqual(fill.output_dir, lora.output_dir)
            self.assertEqual(fill.adapter_path, lora.adapter_path)
            self.assertTrue(fill.merge_adapter)
            self.assertEqual(fill.seed, 7)
            self.assertEqual(json.loads((target_dir / "eval/gen_telemetry.json").read_text()), {"seed": 7})
            self.assertIsNone(fill.max_samples)
            self.assertEqual(fill.prompt_filter, "all")
            self.assertEqual(calls[-1][2], "maxife_lab.maxife_bridge")
            self.assertIn("local_judge", calls[-1])

    def test_notebook_vllm_import_failure_falls_back_to_hf(self) -> None:
        def unavailable(cmd):
            self.assertEqual(cmd[1], "-c")
            raise subprocess.CalledProcessError(1, cmd)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as output:
            scope = dict(
                DRIVE_WORK_DIR=Path(tmp), MAXIFE_DIR=Path(tmp), GPU_PROFILE={"recommended_gen_batch_size": 32},
                INSTALL_VLLM=True, run_streaming=unavailable,
            )
            exec(self._code(3).split("summary_file =")[0], scope)
            args = generate.parse_args(scope["generation_command"](Path(tmp), 42)[3:])
            self.assertEqual(args.backend, "hf")
            self.assertEqual(args.batch_size, 32)
            self.assertIsNone(args.max_samples)
            self.assertIn("自动回退", output.getvalue())

    def test_notebook_structure_and_ast_compilation(self) -> None:
        self.assertTrue(NOTEBOOK_PATH.is_file(), f"Notebook missing: {NOTEBOOK_PATH}")
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)

        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 9)

        md_cells = [c for c in cells if c.get("cell_type") == "markdown"]
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(md_cells), 1)
        self.assertGreaterEqual(len(code_cells), 8)

        full_text_parts: List[str] = []
        for idx, cell in enumerate(cells):
            source = cell.get("source", [])
            text = "".join(source) if isinstance(source, list) else str(source)
            self.assertTrue(text.strip(), f"Cell {idx} ({cell.get('id')}) must be non-empty")
            full_text_parts.append(text)

            if cell.get("cell_type") == "code":
                self.assertNotIn("subprocess.run(", text)
                try:
                    tree = ast.parse(text, filename=f"notebook_cell_{idx}")
                    compile(tree, f"notebook_cell_{idx}", "exec")
                except SyntaxError as exc:
                    self.fail(f"SyntaxError in notebook code cell {idx} ({cell.get('id')}): {exc}")

        combined = "\n".join(full_text_parts)
        for required_token in (
            "def run_streaming(cmd)",
            "subprocess.Popen(",
            'SYNC_MODE = "github"',
            'GITHUB_REPO_URL = "https://github.com/peacewalker451/llm-research.git"',
            "INSTALL_VLLM = False",
            'GEN_BACKEND = "vllm" if INSTALL_VLLM else "hf"',
            'PROMPT_FILTER = "has_rule"',
            "MAX_NEW_TOKENS = 768",
            "MAX_SAMPLES = None",
            "detect_gpu_profile",
            "requirements_colab.txt",
            "OPPO-Mente-Lab/MaXIFE",
            "maxife_lab.generate",
            "maxife_lab.maxife_bridge",
            "maxife_lab.data_pool",
            "maxife_lab.features",
            "maxife_lab.selectors",
            "maxife_lab.train_lora",
            "maxife_lab.analysis",
            "professor_report.md",
            "local_judge",
        ):
            self.assertIn(required_token, combined)


if __name__ == "__main__":
    unittest.main()
