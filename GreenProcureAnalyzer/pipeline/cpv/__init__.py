"""CPV classification: gates, seed lookup, cache, lexical shortlist, then a
batched language-model call. Results are cached in Output/.cpv_cache.json.
"""
from .classifier import CPVClassifier  # noqa: F401
