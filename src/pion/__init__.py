"""Pure PyTorch implementation of Pion with optional Gefen state compression.

References:
    - Pion: *A Spectrum-Preserving Optimizer via Orthogonal Equivalence Transformation*
      (arXiv:2605.12492).
    - Gefen: *Optimized Stochastic Optimizer* (arXiv:2606.13894).

Key design choices:
    - 2D matrix parameters (excluding embeddings, LM heads, and explicitly skipped
      weights) use Pion's spectrum-preserving orthogonal equivalence updates.
    - Non-matrix, 1D (biases, norms), embedding, and LM head parameters always use
      decoupled AdamW.
    - Pion does **not** require a second moment (``use_second_momentum=False`` by
      default, matching the paper's 1.3B pretraining and GRPO RL recipes).
    - Set ``compress_state=True`` to compress 2D Pion momentum buffers (and optional
      second moments) to 8-bit (~4x smaller) or 4-bit block-scaled (~7.5x smaller)
      with exact 1D k-means DP codebooks and unbiased stochastic rounding for 4-bit.
"""

from .optimizer import (
    Pion,
    PionOrthoExp,
    route_to_adamw_by_name,
    tag_parameters_for_pion,
)

__all__ = [
    "Pion",
    "PionOrthoExp",
    "route_to_adamw_by_name",
    "tag_parameters_for_pion",
]
