"""InternVL3.5 with PIO-FVLM VE-stage visual-token pruning.

This package mirrors ``qwen/`` and ``llava/`` in PIO-FVLM: it provides a
pruning-aware wrapper around InternVL3.5 (OpenGVLab/InternVL3_5-*) that keeps
the vision encoder numerically identical to the stock model and only prunes
visual tokens at the VE-stage boundary (post pixel-shuffle + mlp1, before the
language model).
"""
