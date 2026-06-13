"""Evaluation harness for Palimpsest.

Two-metric discipline (see ``docs/DECISIONS.md``): judge-based benchmark numbers (LoCoMo, later
LongMemEval) are *directional* — same answerer, judge, question order, and prompt skeleton across
baselines, only the context block differs, so the claim is **lift over baseline**. The headline
differentiator claims rest on a separate judge-free custom test set (later phases).

All providers run through one ``harness.answer`` seam; ``metrics`` logs per-query tokens + latency
alongside correctness so cost is reported next to quality.
"""
