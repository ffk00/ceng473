"""Trains the synthetic-only Turkish PHI NER model. Owner: A.

    python -m ceng473.guard.train --out models/phi-ner-synth
    python -m ceng473.guard.train --out models/phi-ner-synth-robust --augment

Base model: dbmdz/bert-base-turkish-cased (MIT). All training text comes from `synth.py`.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import get_args

from ceng473.guard.ner import MAX_TOKENS, bio_to_spans, pick_device
from ceng473.guard.synth import make_dataset
from ceng473.schemas import PhiLabel, PhiSpan

BASE = "dbmdz/bert-base-turkish-cased"
LABELS = ["O"] + [f"{p}-{label}" for label in get_args(PhiLabel) for p in "BI"]


def encode(tokenizer, text: str, spans: list[PhiSpan]) -> dict:
    enc = tokenizer(text, truncation=True, max_length=MAX_TOKENS, return_offsets_mapping=True)
    tags = []
    for s, e in enc["offset_mapping"]:
        hit = next((sp for sp in spans if s < sp.end and sp.start < e), None) if s != e else None
        tags.append(-100 if s == e else 0 if hit is None else LABELS.index(f"{'B' if s <= hit.start else 'I'}-{hit.label}"))
    return {"input_ids": enc["input_ids"], "labels": tags, "offsets": enc["offset_mapping"], "text": text}


def _batch(torch, rows: list[dict], pad: int, device: str):
    n = max(len(r["input_ids"]) for r in rows)
    ids = torch.tensor([r["input_ids"] + [pad] * (n - len(r["input_ids"])) for r in rows], device=device)
    mask = torch.tensor([[1] * len(r["input_ids"]) + [0] * (n - len(r["input_ids"])) for r in rows], device=device)
    labels = torch.tensor([r["labels"] + [-100] * (n - len(r["labels"])) for r in rows], device=device)
    return ids, mask, labels


def evaluate(torch, model, rows: list[dict], pad: int, device: str) -> dict:
    tp = n_pred = n_gold = 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            chunk = rows[i:i + 32]
            ids, mask, _ = _batch(torch, chunk, pad, device)
            pred = model(input_ids=ids, attention_mask=mask).logits.argmax(-1).cpu().tolist()
            for r, p in zip(chunk, pred):
                got = set(bio_to_spans([LABELS[x] for x in p[:len(r["offsets"])]], r["offsets"], r["text"]))
                gold = set(bio_to_spans([LABELS[max(x, 0)] for x in r["labels"]], r["offsets"], r["text"]))
                tp, n_pred, n_gold = tp + len(got & gold), n_pred + len(got), n_gold + len(gold)
    p, r_ = tp / max(n_pred, 1), tp / max(n_gold, 1)
    return {"precision": round(p, 4), "recall": round(r_, 4), "f1": round(2 * p * r_ / max(p + r_, 1e-9), 4), "gold_spans": n_gold}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--augment", action="store_true", help="also train on disguised PHI")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=473)
    a = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch.manual_seed(a.seed)
    rng, device = random.Random(a.seed), pick_device()
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForTokenClassification.from_pretrained(
        BASE, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id={v: k for k, v in enumerate(LABELS)}).to(device)
    train = [encode(tok, *ex) for ex in make_dataset(a.n, a.seed, a.augment)]
    dev = [encode(tok, *ex) for ex in make_dataset(500, a.seed + 1, a.augment)]

    steps = a.epochs * (len(train) // a.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = max(steps // 10, 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(steps - warm, 1))))
    t0, step = time.time(), 0
    for epoch in range(a.epochs):
        model.train()
        rng.shuffle(train)
        for i in range(0, len(train) - a.batch + 1, a.batch):
            ids, mask, labels = _batch(torch, train[i:i + a.batch], tok.pad_token_id, device)
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                print(f"step {step}/{steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        dev_scores = evaluate(torch, model, dev, tok.pad_token_id, device)
        print(f"epoch {epoch + 1} dev {dev_scores}", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    (a.out / "training.json").write_text(json.dumps({
        "base": BASE, "augment": a.augment, "examples": a.n, "epochs": a.epochs, "batch": a.batch, "lr": a.lr,
        "seed": a.seed, "dev": dev_scores, "minutes": round((time.time() - t0) / 60, 1)}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
