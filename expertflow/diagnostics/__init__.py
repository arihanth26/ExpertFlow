"""Numerical-correctness diagnostics (layer-by-layer equivalence of EP and stock Hugging Face models).

Modules:
  equivalence  hooks, runners (free running, teacher forced), metrics, reference storage
  phase1       stock HF references on CPU (float32 truth, bfloat16 reference)
  phase2       expert-parallel runs (bf16 and fp32) compared with the Phase 1 references
  verdict      the predeclared decision procedure of docs/correctness.md
"""
