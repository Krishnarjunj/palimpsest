"""Probabilistic-edge clients (Ollama chat/embeddings, the NLI head).

Everything in this subpackage loads weights or makes network calls and therefore sits *behind* the
record-replay cassette boundary. The deterministic core never imports it directly — it depends only
on the :class:`palimpsest.ports.Clock` / :class:`~palimpsest.ports.Classifier` /
:class:`~palimpsest.ports.Embedder` protocols.
"""
