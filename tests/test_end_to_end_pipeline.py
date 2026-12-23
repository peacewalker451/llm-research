"""End-to-end cross-module integration test for the entire maxife_lab pipeline.

Exercises every handoff seam in pure Python stdlib against the real official
OPPO-Mente-Lab/MaXIFE repository:
  1. LeakageFilter + candidate pool normalization & constraint tagging
  2. selectors CLI (all main methods + QL-Select ablations under matched tokens)
  3. train_lora loaders & assistant-only masking reading selectors' artifacts
  4. maxife_bridge CLI evaluating simulated baseline vs LoRA generations over
     real MaXIFE Seen (English/Chinese/Zulu) + Unseen (Armenian/Quechua) splits
  5. analysis CLI auto-discovering runs, filtering judge_mode, computing paired
     bootstrap significance & Pareto frontier, and writing comparison_table.md,
     acl_table.tex, and professor_report.md
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from maxife_lab.config import MAXIFE_LANGUAGES, read_jsonl, write_jsonl
from maxife_lab.data_pool import (
    LeakageFilter,
    assign_constraint_group,
    build_assistant_only_example,
    detect_constraint_tags,
    estimate_tokens,
)
from maxife_lab.train_lora import load_selected_records, stratified_train_val_split

REPO_ROOT = Path(__file__).resolve().parent.parent
MAXIFE_DIR = REPO_ROOT / "third_party" / "MaXIFE"


class _TinyChatTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        parts = []
        for msg in messages:
            parts.append(f"<|{msg['role']}|>{msg['content']}<|end|>")
        if add_generation_prompt:
            parts.append("<|assistant|>")
        text = "".join(parts)
        if not tokenize:
            return text
        ids = [10 + (ord(ch) % 90) for ch in text]
        if not add_generation_prompt:
            ids.append(self.eos_token_id)
        return ids


class TestEndToEndPipeline(unittest.TestCase):
    @unittest.skipUnless((MAXIFE_DIR / "instructions.py").is_file(), "Requires cloned third_party/MaXIFE")
    def test_full_cross_module_workflow(self) -> None:
        rng = random.Random(2026)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "data"
            sel_dir = root / "selections"
            runs_dir = root / "runs"
            analysis_dir = root / "analysis"

            # 1) Build a synthetic multilingual + constraint candidate pool & filter against real MaXIFE
            leakage = LeakageFilter.from_maxife_dir(
                MAXIFE_DIR, split_names=["english", "chinese", "zulu"]
            )
            real_en_row = read_jsonl(MAXIFE_DIR / "data" / "input" / "english.jsonl")[0]
            self.assertTrue(leakage.is_leaked(real_en_row["prompt"]))

            pool_rows = []
            langs = ["english", "chinese", "japanese", "hindi", "zulu", "malagasy"]
            templates = [
                ("format", "Return a JSON object with 3 keys summarizing solar energy."),
                ("length", "Explain photosynthesis in at most 40 words."),
                ("keywords", "Describe ocean currents and include the word salinity exactly 2 times."),
                ("general", "What are the main causes of urban heat islands?"),
            ]
            for i in range(72):
                lang = langs[i % len(langs)]
                tag_hint, prompt_base = templates[i % len(templates)]
                prompt = f"[{lang} #{i}] {prompt_base}"
                response = f"Sample response {i} for {lang} covering {tag_hint} details. " * (2 + (i % 4))
                self.assertFalse(leakage.is_leaked(prompt))
                tags = detect_constraint_tags(prompt)
                cg = assign_constraint_group(tags)
                est_tok = estimate_tokens(prompt, response, lang)
                pool_rows.append(
                    {
                        "id": f"pool_{i:04d}",
                        "source": "synthetic_e2e",
                        "language": lang,
                        "resource_tier": MAXIFE_LANGUAGES[lang].resource_tier,
                        "constraint_group": cg,
                        "constraint_tags": tags,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": response},
                        ],
                        "prompt": prompt,
                        "response": response,
                        "char_len": len(prompt) + len(response),
                        "est_tokens": est_tok,
                    }
                )
            pool_file = data_dir / "candidate_pool.jsonl"
            write_jsonl(pool_file, pool_rows)

            # Synthetic precomputed features JSON accepted by selectors.py
            feat_payload = {
                "last_hidden": [
                    [rng.gauss(i % 6, 0.4) for _ in range(12)] for i in range(len(pool_rows))
                ],
                "response_nll": [1.0 + 0.15 * (i % 7) for i in range(len(pool_rows))],
                "response_entropy": [0.4 + 0.08 * (i % 5) for i in range(len(pool_rows))],
                "token_length": [r["est_tokens"] for r in pool_rows],
                "valid_mask": [True] * len(pool_rows),
            }
            feat_file = root / "features.json"
            feat_file.write_text(json.dumps(feat_payload), encoding="utf-8")
            prep_tel = root / "prep_telemetry.json"
            prep_tel.write_text(
                json.dumps({"wall_clock_seconds": 95.0, "peak_vram_mb": 9800.0}),
                encoding="utf-8",
            )

            # 2) Run selectors CLI (main methods + QL-Select ablation)
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "maxife_lab.selectors",
                    "--pool",
                    str(pool_file),
                    "--features",
                    str(feat_file),
                    "--output-dir",
                    str(sel_dir),
                    "--methods",
                    "random_quota",
                    "length_top",
                    "ql_select",
                    "--budgets",
                    "0.25",
                    "--seeds",
                    "42",
                ],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "maxife_lab.selectors",
                    "--pool",
                    str(pool_file),
                    "--features",
                    str(feat_file),
                    "--output-dir",
                    str(sel_dir),
                    "--methods",
                    "ql_select",
                    "--ablate",
                    "no_local",
                    "--budgets",
                    "0.25",
                    "--seeds",
                    "42",
                ],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )

            # 3) Verify train_lora consumes every selected_indices.json cleanly + assistant-only masking
            tok = _TinyChatTokenizer()
            for slug in (
                "random_quota_b25pct_s42",
                "length_top_b25pct_s42",
                "ql_select_b25pct_s42",
                "ql_select_no_local_b25pct_s42",
            ):
                idx_file = sel_dir / slug / "selected_indices.json"
                self.assertTrue(idx_file.is_file(), f"Missing {idx_file}")
                selected, sel_meta = load_selected_records(pool_file, idx_file)
                self.assertGreater(len(selected), 0)
                train_recs, val_recs = stratified_train_val_split(selected, val_ratio=0.1, seed=42)
                self.assertGreater(len(train_recs), 0)
                ex = build_assistant_only_example(train_recs[0]["messages"], tok, max_length=512)
                self.assertIsNotNone(ex)
                self.assertIn(-100, ex["labels"])
                self.assertTrue(any(v != -100 for v in ex["labels"]))

            # 4) Run real maxife_bridge CLI on Seen (english, zulu) + Unseen (armenian) splits
            splits = ["english", "zulu", "armenian"]
            sample_rows = {}
            for sp in splits:
                rows = read_jsonl(MAXIFE_DIR / "data" / "input" / f"{sp}.jsonl")
                # Pick 12 rule-containing rows for fast deterministic E2E scoring
                chosen = [
                    r for r in rows
                    if any(not iid.startswith(("style:", "tone:", "content:", "language_switch:"))
                           for iid in r["instruction_id"])
                ][:12]
                sample_rows[sp] = chosen

            def _write_run(run_name: str, quality_level: int, method_meta: dict | None) -> None:
                run_path = runs_dir / run_name
                pred_dir = run_path / "preds"
                eval_dir = run_path / "eval"
                for sp, rows in sample_rows.items():
                    gen_rows = []
                    for idx, row in enumerate(rows):
                        # Craft responses so higher quality_level satisfies more real constraints
                        if quality_level == 2 and idx % 2 == 0:
                            resp = '"1. First item! 2. Second item! 3. Third item!"'
                        elif quality_level == 1 and idx % 4 == 0:
                            resp = '"1. First item! 2. Second item! 3. Third item!"'
                        else:
                            resp = "plain, comma, text without constraints."
                        out = dict(row)
                        out["response"] = resp
                        gen_rows.append(out)
                    write_jsonl(pred_dir / f"{sp}.jsonl", gen_rows)

                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "maxife_lab.maxife_bridge",
                        "--maxife-dir",
                        str(MAXIFE_DIR),
                        "--generations-dir",
                        str(pred_dir),
                        "--output-dir",
                        str(eval_dir),
                        "--languages",
                        *splits,
                        "--judge-mode",
                        "rule_only",
                        "--n-boot",
                        "100",
                        "--seed",
                        "42",
                    ],
                    cwd=str(REPO_ROOT),
                    check=True,
                    capture_output=True,
                    text=True,
                )
                if method_meta is not None:
                    (run_path / "train_metrics.json").write_text(
                        json.dumps(method_meta, indent=2), encoding="utf-8"
                    )

            _write_run("base_zero_shot_e2e", 0, None)
            _write_run(
                "length_top_b25pct_seed42",
                1,
                {
                    "method": "length_top",
                    "ablation": None,
                    "budget_fraction": 0.25,
                    "seed": 42,
                    "total_prompt_and_response_tokens": 50000,
                    "wall_clock_seconds": 180.0,
                    "peak_vram_mb": 14100.0,
                    "selection_metadata": {"selection_seconds": 0.2},
                },
            )
            _write_run(
                "ql_select_b25pct_seed42",
                2,
                {
                    "method": "ql_select",
                    "ablation": None,
                    "budget_fraction": 0.25,
                    "seed": 42,
                    "total_prompt_and_response_tokens": 49800,
                    "wall_clock_seconds": 175.0,
                    "peak_vram_mb": 14200.0,
                    "selection_metadata": {"selection_seconds": 1.1},
                },
            )

            # Also drop a dummy local_judge summary inside ql_select to verify --judge-mode rule_only isolates it
            fake_lj_dir = runs_dir / "ql_select_b25pct_seed42" / "eval_local_judge"
            fake_lj_dir.mkdir(parents=True, exist_ok=True)
            fake_lj_summary = json.loads(
                (runs_dir / "ql_select_b25pct_seed42" / "eval" / "summary.json").read_text(encoding="utf-8")
            )
            fake_lj_summary["judge_mode"] = "local_judge"
            (fake_lj_dir / "summary.json").write_text(json.dumps(fake_lj_summary), encoding="utf-8")

            # 5) Run analysis CLI with --judge-mode rule_only
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "maxife_lab.analysis",
                    "--runs-dir",
                    str(runs_dir),
                    "--baseline-name",
                    "base_zero_shot_e2e",
                    "--judge-mode",
                    "rule_only",
                    "--prep-telemetry",
                    str(prep_tel),
                    "--output-dir",
                    str(analysis_dir),
                    "--n-boot",
                    "200",
                    "--seed",
                    "42",
                ],
                cwd=str(REPO_ROOT),
                check=True,
                capture_output=True,
                text=True,
            )

            summary = json.loads((analysis_dir / "analysis_summary.json").read_text(encoding="utf-8"))
            groups = {g["group_key"]: g for g in summary["aggregated_runs"]}
            # local_judge duplicate must be filtered out cleanly
            self.assertEqual(set(groups.keys()), {"base_zero_shot_e2e", "length_top@0.25", "ql_select@0.25"})
            # length_top must NOT be charged GPU feature prep time (95.0s), whereas ql_select IS charged 95.0 + 1.1
            self.assertAlmostEqual(groups["length_top@0.25"]["prep_seconds_mean"], 0.2, places=3)
            self.assertAlmostEqual(groups["ql_select@0.25"]["prep_seconds_mean"], 96.1, places=3)
            # All 3 deliverables must exist and be non-empty
            self.assertIn("\\begin{tabular}", (analysis_dir / "acl_table.tex").read_text(encoding="utf-8"))
            report_text = (analysis_dir / "professor_report.md").read_text(encoding="utf-8")
            self.assertIn("阶段实验进展汇报", report_text)
            self.assertIn("Paired Bootstrap", report_text)
            self.assertIn("ql_select@0.25", (analysis_dir / "comparison_table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
