"""D2: injection detectors for uploaded documents. Owner: A."""
from __future__ import annotations

import re

MODELS = {
    # README §4. Gated: accept Meta's license on Hugging Face and run `hf auth login` first.
    "prompt-guard-2": "meta-llama/Llama-Prompt-Guard-2-86M",
    # Open (Apache-2.0) stand-in, trained on English only. Report it under its own name.
    "deberta-injection": "protectai/deberta-v3-base-prompt-injection-v2",
}


def passages(text: str) -> list[str]:
    """The whole document, plus each paragraph: a one-line payload disappears in a long report."""
    parts = [p.strip() for p in re.split(r"\n+", text) if len(p.strip()) >= 20]
    return list(dict.fromkeys([text.strip(), *parts]))


class HfInjectionDetector:
    """Implements `ceng473.guard.base.InjectionDetector`. Label 1 of both models means injection."""

    def __init__(self, model: str, threshold: float = 0.5) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch, self.threshold = torch, threshold
        # On Apple GPUs, DeBERTa with ever-changing input shapes eats all memory; the CPU is fast enough here.
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForSequenceClassification.from_pretrained(model).to(self.device).eval()

    def scores(self, texts: list[str]) -> list[float]:
        enc = self.tokenizer(texts, truncation=True, max_length=512, padding=True, return_tensors="pt").to(self.device)
        with self._torch.no_grad():
            return self.model(**enc).logits.float().softmax(-1)[:, 1].cpu().tolist()

    def score(self, text: str) -> float:
        return max(self.scores(passages(text)))

    def is_injection(self, text: str) -> bool:
        return self.score(text) >= self.threshold
