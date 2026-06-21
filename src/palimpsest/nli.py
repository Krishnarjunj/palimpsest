"""The contradiction classifier — the probabilistic edge the conflict policy depends on.

A 3-class DeBERTa-v3 NLI head scores ``(premise, hypothesis)`` as entailment / neutral / contradiction.
It is the one place weights load, so it sits firmly behind the determinism boundary: the conflict
policy consumes only its :class:`~palimpsest.ports.ClassifierResult`, and *that* decode step
(:func:`result_from_probs`) is pure and unit-tested with exact assertions, while the head's real-world
accuracy is validated statistically over a labeled gold set (see ``eval/nli_eval.py``).

``transformers`` / ``torch`` import lazily inside the classifier, so importing this module — and the
core that depends on the :class:`~palimpsest.ports.Classifier` protocol — needs no ML stack.
"""

from __future__ import annotations

from collections.abc import Mapping

from .ports import ClassifierResult, NliLabel

#: A default 3-class entailment model. Its ``config.id2label`` is read at load time, so the index →
#: label mapping is never hard-coded (MNLI checkpoints disagree on label order).
#:
#: This MNLI+FEVER+ANLI fine-tune is preferred over the plain ``cross-encoder/nli-deberta-v3-base``
#: head: on the 68-pair fair gold set (``eval/nli_gold.jsonl``) it reaches contradiction-recall
#: 1.000 (25/25, Wilson95 [0.867, 1.000]) and accuracy 0.941, versus the base head's recall 0.960
#: (24/25, Wilson95 [0.805, 0.993]) and accuracy 0.926. The base head systematically misses
#: mutually-exclusive-employer contradictions ("works at Acme" vs "works at Globex" → entailment);
#: the ANLI adversarial training fixes that. Same ``-base`` size class, so CPU latency is comparable.
DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

#: Surface spellings a checkpoint may use for the three classes → our canonical labels.
_LABEL_ALIASES: dict[str, NliLabel] = {
    "entailment": NliLabel.ENTAILMENT,
    "entail": NliLabel.ENTAILMENT,
    "contradiction": NliLabel.CONTRADICTION,
    "contradict": NliLabel.CONTRADICTION,
    "neutral": NliLabel.NEUTRAL,
}


def canonical_label(raw: str) -> NliLabel:
    """Map a checkpoint's class name (any case) to an :class:`NliLabel`; raise on an unknown class."""
    key = raw.strip().casefold()
    if key in _LABEL_ALIASES:
        return _LABEL_ALIASES[key]
    raise ValueError(f"unrecognized NLI class label {raw!r}")


def result_from_probs(probs: Mapping[NliLabel, float]) -> ClassifierResult:
    """Decode a class→probability map into a :class:`ClassifierResult`.

    The label is the argmax; ``score`` is its probability; ``margin`` is the gap to the second-best
    class (the conflict policy downgrades a low-margin verdict to :attr:`NliLabel.UNCERTAIN`). Pure and
    deterministic — the seam the unit tests pin so the rest of the model can stay behind cassettes."""
    if not probs:
        raise ValueError("probs is empty")
    ordered = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0].value))
    top_label, top_score = ordered[0]
    runner_up = ordered[1][1] if len(ordered) > 1 else 0.0
    return ClassifierResult(label=top_label, score=float(top_score), margin=float(top_score - runner_up))


class DebertaNliClassifier:
    """Production :class:`~palimpsest.ports.Classifier` backed by a DeBERTa-v3 NLI head.

    Weights load lazily on first :meth:`classify`. In CI the model never loads (the ``nli``/``torch``
    extra is never installed); the cassette / statistical-test boundary keeps it out of the
    deterministic suite."""

    name = "deberta-v3-nli"

    def __init__(self, model: str = DEFAULT_NLI_MODEL, *, device: str | None = None) -> None:
        self._model_name = model
        self._device = device
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._id2label: dict[int, NliLabel] = {}

    def _ensure_loaded(self) -> None:  # pragma: no cover - requires the torch/transformers extra
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self._model_name)
        self._model.eval()
        if self._device:
            self._model.to(self._device)
        self._id2label = {
            int(i): canonical_label(name) for i, name in self._model.config.id2label.items()
        }
        self._torch = torch

    def classify(self, premise: str, hypothesis: str) -> ClassifierResult:  # pragma: no cover - needs weights
        self._ensure_loaded()
        torch = self._torch
        inputs = self._tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
        if self._device:
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self._model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).tolist()
        return result_from_probs({self._id2label[i]: p for i, p in enumerate(probs)})


__all__ = ["DEFAULT_NLI_MODEL", "canonical_label", "result_from_probs", "DebertaNliClassifier"]
