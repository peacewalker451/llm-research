#!/usr/bin/env python3
"""A tiny real seq2seq smoke test for the master's routing hypothesis.

This uses a frozen Hugging Face mBART-shaped model and trains only low-rank
residual adapters plus either a linear or RBF quasi-linear router.  The model
is intentionally tiny and the data are synthetic, so the run validates the
forward/backward plumbing and split design, not language quality.

The full thesis version replaces the checkpoint/data with a real multilingual
base model and MaXIFE.  A selected-token loss is used here to avoid computing a
250k-way vocabulary softmax on CPU; it is equivalent to a two-label constrained
generation task for the smoke test.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_examples():
    languages = ["English", "Spanish", "Japanese", "Chinese"]
    tasks = ["sentiment", "parity", "choice"]
    examples = []
    for li, language in enumerate(languages):
        family = li // 2
        for ti, task in enumerate(tasks):
            for j in range(16):
                value = (j + ti) % 2
                if task == "sentiment":
                    core = f"Classify sentiment: good or bad. value {j}."
                elif task == "parity":
                    core = f"Is the number {j} even or odd?"
                else:
                    core = f"Choose yes or no for statement {j}."
                prefix = "" if language == "English" else f"{language} instruction: "
                examples.append(
                    {
                        "text": prefix + core,
                        "answer": value,
                        "language": li,
                        "task": ti,
                        # The hidden expert policy combines language family and task.
                        "expert": (ti + family) % 3,
                    }
                )
    return examples


def split_examples(examples):
    # Deliberately hold out two language x task combinations.
    held_out = {(2, 1), (3, 2)}
    train = [e for e in examples if (e["language"], e["task"]) not in held_out]
    test = [e for e in examples if (e["language"], e["task"]) in held_out]
    return train, test


def encode(examples, tokenizer):
    texts = [e["text"] for e in examples]
    batch = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    answers = torch.tensor([e["answer"] for e in examples], dtype=torch.long)
    languages = torch.tensor([e["language"] for e in examples], dtype=torch.long)
    tasks = torch.tensor([e["task"] for e in examples], dtype=torch.long)
    experts = torch.tensor([e["expert"] for e in examples], dtype=torch.long)
    return batch, answers, languages, tasks, experts


def router_features(pooled, languages, tasks):
    # Language/task metadata are available in the real system from a detector
    # and a cheap constraint classifier; pooled hidden states carry semantics.
    lang = torch.nn.functional.one_hot(languages, num_classes=4).float()
    task = torch.nn.functional.one_hot(tasks, num_classes=3).float()
    return torch.cat([pooled, lang, task], dim=-1)


class AdapterRouter(nn.Module):
    def __init__(self, hidden, feature_dim, experts, kind, anchors):
        super().__init__()
        rank = min(4, hidden)
        self.down = nn.ParameterList([nn.Parameter(torch.randn(hidden, rank) * 0.05) for _ in range(experts)])
        self.up = nn.ParameterList([nn.Parameter(torch.randn(rank, hidden) * 0.05) for _ in range(experts)])
        self.kind = kind
        self.experts = experts
        if kind == "linear":
            self.router = nn.Linear(feature_dim, experts)
            self.register_buffer("anchors", torch.empty(0))
        else:
            self.router = nn.Linear(feature_dim, experts)
            self.register_buffer("anchors", anchors)
            self.bandwidth = 1.5

    def route(self, features):
        if self.kind == "linear":
            return self.router(features).softmax(-1)
        dist2 = ((features[:, None, :] - self.anchors[None, :, :]) ** 2).mean(-1)
        phi = torch.exp(-dist2 / (2 * self.bandwidth**2))
        phi = phi / (phi.sum(-1, keepdim=True) + 1e-8)
        # Local linear logits, plus a global linear fallback.
        local = torch.einsum("na,adk,nd->nk", phi, self.local, features)
        return (self.router(features) + local).softmax(-1)

    def build_parameters(self, feature_dim):
        if self.kind == "quasi_linear":
            self.local = nn.Parameter(torch.randn(self.anchors.size(0), feature_dim, self.experts) * 0.02)

    def forward(self, hidden, mask, features, decoder_start, lm_head, label_ids, decoder):
        weights = self.route(features)
        deltas = torch.stack([((hidden @ down) @ up) for down, up in zip(self.down, self.up)], dim=1)
        mixed = hidden + (weights[:, :, None, None] * deltas).sum(1)
        dec = decoder(
            input_ids=decoder_start,
            encoder_hidden_states=mixed,
            encoder_attention_mask=mask,
        ).last_hidden_state[:, 0]
        logits = dec @ lm_head[label_ids].T
        return logits, weights


def run(seed, epochs, model_name):
    seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.src_lang = "en_XX"
    tokenizer.tgt_lang = "en_XX"
    base = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    base.config.decoder_start_token_id = tokenizer.lang_code_to_id["en_XX"]
    base.eval()
    for param in base.parameters():
        param.requires_grad_(False)

    train_examples, test_examples = split_examples(make_examples())
    train_batch, train_y, train_lang, train_task, train_expert = encode(train_examples, tokenizer)
    test_batch, test_y, test_lang, test_task, test_expert = encode(test_examples, tokenizer)
    with torch.no_grad():
        train_hidden = base.model.encoder(**train_batch).last_hidden_state
        test_hidden = base.model.encoder(**test_batch).last_hidden_state
    train_mask, test_mask = train_batch.attention_mask, test_batch.attention_mask
    train_pool = (train_hidden * train_mask.unsqueeze(-1)).sum(1) / train_mask.sum(1, keepdim=True)
    test_pool = (test_hidden * test_mask.unsqueeze(-1)).sum(1) / test_mask.sum(1, keepdim=True)
    train_features = router_features(train_pool, train_lang, train_task)
    test_features = router_features(test_pool, test_lang, test_task)
    label_ids = torch.tensor(
        [tokenizer("A", add_special_tokens=False).input_ids[0], tokenizer("B", add_special_tokens=False).input_ids[0]],
        dtype=torch.long,
    )
    start_train = torch.full((len(train_examples), 1), base.config.decoder_start_token_id, dtype=torch.long)
    start_test = torch.full((len(test_examples), 1), base.config.decoder_start_token_id, dtype=torch.long)
    feature_dim = train_features.size(-1)
    out = {"seed": seed, "epochs": epochs, "train_size": len(train_examples), "test_size": len(test_examples)}
    for kind in ("linear", "quasi_linear"):
        anchors = train_features[torch.linspace(0, len(train_features) - 1, 6).long()]
        router = AdapterRouter(base.config.d_model, feature_dim, 3, kind, anchors)
        router.build_parameters(feature_dim)
        optimizer = torch.optim.AdamW(router.parameters(), lr=0.08, weight_decay=1e-4)
        start = time.perf_counter()
        for _ in range(epochs):
            logits, weights = router(
                train_hidden,
                train_mask,
                train_features,
                start_train,
                base.lm_head.weight,
                label_ids,
                base.model.decoder,
            )
            route_logits = torch.log(weights.clamp_min(1e-8))
            loss = nn.functional.cross_entropy(logits, train_y) + 0.3 * nn.functional.nll_loss(route_logits, train_expert)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        elapsed = time.perf_counter() - start
        with torch.no_grad():
            train_logits, train_weights = router(train_hidden, train_mask, train_features, start_train, base.lm_head.weight, label_ids, base.model.decoder)
            test_logits, test_weights = router(test_hidden, test_mask, test_features, start_test, base.lm_head.weight, label_ids, base.model.decoder)

        def score(logits, weights, y, expert):
            p = logits.softmax(-1)
            return {
                "answer_accuracy": float((logits.argmax(-1) == y).float().mean()),
                "answer_nll": float(nn.functional.cross_entropy(logits, y)),
                "route_accuracy": float((weights.argmax(-1) == expert).float().mean()),
                "route_entropy": float(-(weights * weights.clamp_min(1e-8).log()).sum(-1).mean()),
                "mean_max_route_probability": float(weights.max(-1).values.mean()),
                "mean_answer_probability": float(p.max(-1).values.mean()),
            }

        out[kind] = {
            "train": score(train_logits, train_weights, train_y, train_expert),
            "held_out_compositions": score(test_logits, test_weights, test_y, test_expert),
            "seconds": elapsed,
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="hf-internal-testing/tiny-random-mbart")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7])
    parser.add_argument("--output", default="llm_research/real_toy_results.json")
    args = parser.parse_args()
    all_results = []
    for seed in args.seeds:
        all_results.append(run(seed, args.epochs, args.model))
    Path(args.output).write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
