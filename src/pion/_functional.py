"""Pure PyTorch mathematical primitives for Pion (arXiv:2605.12492).

Core idea:
    Instead of additive updates ``W <- W - eta * G`` (which drift the singular-value
    spectrum of ``W``), Pion moves along the orthogonal-equivalence orbit:

        W <- exp(A_out) W exp(A_in)

    where ``A_in`` (``n x n``) and ``A_out`` (``m x m``) are **skew-symmetric**
    Lie algebra generators (``A + A^T = 0``), so ``exp(A_in) in SO(n)`` and
    ``exp(A_out) in SO(m)`` preserve all singular values of ``W``.

    Each matrix exponential is evaluated directly on ``W`` via a truncated Taylor
    series of degree ``d`` without forming dense ``exp(A)`` unless parallel transport
    of ambient momentum requires it.

    All primitives in this module are stateless, pure PyTorch, and free of Megatron
    or ``emerging_optimizers`` dependencies.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch

DEFAULT_NS_COEFFS: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
"""Quintic Newton-Schulz coefficients matching Muon and ``pion_msign.py``."""


def skew_generators(
    w: torch.Tensor,
    g: torch.Tensor,
    side: str = "both",
    scale: float = 1.0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Project Euclidean gradient ``g`` into skew-symmetric Lie generators.

    The Riemannian gradient of ``L(exp(A_out) W exp(A_in))`` at ``A_in = 0``,
    ``A_out = 0`` projected onto ``so(n) x so(m)`` is proportional to:

        G_in  = scale * (W^T G - G^T W)   # shape (n, n), right/input action
        G_out = scale * (G W^T - W G^T)   # shape (m, m), left/output action

    Conventions used in the official repository:
        - ``scale = 1.0`` matches ``megatron-lm/.../pion.py`` (``lie_lie`` and
          ``transported_ambient_ambient``).
        - ``scale = 0.5`` matches ``megatron-lm/.../pion_msign.py`` (``msign``).

    Only computes the generator(s) required for ``side`` (``"in"``, ``"out"``,
    or ``"both"``) to avoid unnecessary matrix multiplications.
    """
    g_in: Optional[torch.Tensor] = None
    g_out: Optional[torch.Tensor] = None

    if side in ("both", "in"):
        wt_g = w.t() @ g
        g_in = wt_g - wt_g.t()
        if scale != 1.0:
            g_in = g_in * scale

    if side in ("both", "out"):
        g_wt = g @ w.t()
        g_out = g_wt - g_wt.t()
        if scale != 1.0:
            g_out = g_out * scale

    return g_in, g_out


def matrix_exp_truncated(
    A: torch.Tensor,
    degree: int,
    left_mult: Optional[torch.Tensor] = None,
    right_mult: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return the non-identity part of the truncated Taylor series of ``exp(A)``.

    Computes ``sum_{k=1}^{degree} A^k / k!``. When ``left_mult=W`` is provided,
    computes ``W @ (exp(A) - I)`` directly via repeated right-multiplication by
    ``A``; when ``right_mult=W`` is provided, computes ``(exp(A) - I) @ W`` via
    repeated left-multiplication by ``A``.

    This avoids materializing ``n x n`` or ``m x m`` matrix powers when ``W`` is
    rectangular and keeps the leading spectral drift at ``O(||A||^{degree+1} / (degree+1)!)``.
    """
    if degree < 1:
        raise ValueError(f"Taylor degree must be >= 1, got {degree}")

    if left_mult is not None:
        powers = left_mult @ A
    elif right_mult is not None:
        powers = A @ right_mult
    else:
        powers = A.clone()

    out = powers.clone()
    for i in range(2, degree + 1):
        if right_mult is not None:
            powers = (A @ powers) / float(i)
        else:
            powers = (powers @ A) / float(i)
        out.add_(powers)
    return out


def matrix_exp_truncated_identity(A: torch.Tensor, degree: int) -> torch.Tensor:
    """Return ``I + A + A^2/2! + ... + A^degree/degree!`` in ``float32``.

    Used for unilateral ``transported_ambient_ambient`` updates so the same
    truncated orthogonal factor ``E`` can be applied to both weight ``W`` and
    ambient momentum ``M``.
    """
    if degree < 1:
        raise ValueError(f"Taylor degree must be >= 1, got {degree}")

    A32 = A.float()
    n = A32.shape[0]
    eye = torch.eye(n, device=A32.device, dtype=torch.float32)
    out = eye.clone()
    term = eye.clone()
    for i in range(1, degree + 1):
        term = (term @ A32) / float(i)
        out.add_(term)
    return out


def newton_schulz(
    G: torch.Tensor,
    steps: int = 5,
    coeffs: Tuple[float, float, float] = DEFAULT_NS_COEFFS,
    eps: float = 1e-7,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Pure PyTorch quintic Newton-Schulz iteration for matrix sign (polar factor).

    Each step applies the odd polynomial ``X <- a X + b (X X^T) X + c (X X^T)^2 X``
    after Frobenius normalization. Because the polynomial is odd, skew-symmetry is
    preserved exactly in real arithmetic: if ``G^T = -G``, then ``output^T = -output``
    up to floating-point rounding.

    Replaces ``emerging_optimizers.orthogonalized_optimizers.muon_utils.newton_schulz``
    with zero external dependencies. Uses ``bfloat16`` internally only on CUDA when
    ``use_bf16=True``; CPU stays in the input dtype for speed and numerical accuracy.
    """
    if G.ndim != 2:
        raise ValueError(f"newton_schulz expects a 2D matrix, got shape {tuple(G.shape)}")
    if steps < 1 or steps >= 100:
        raise ValueError(f"ns_steps must be in [1, 99], got {steps}")
    if len(coeffs) != 3:
        raise ValueError(f"coeffs must have length 3, got {len(coeffs)}")

    a, b, c = coeffs
    orig_dtype = G.dtype
    work_dtype = torch.bfloat16 if (use_bf16 and G.device.type == "cuda") else orig_dtype
    x = G.to(dtype=work_dtype)

    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.t().contiguous()

    norm = x.norm().clamp(min=eps)
    x = x / norm
    for _ in range(steps):
        gram = x @ x.t()
        gram_update = torch.addmm(gram, gram, gram, beta=b, alpha=c)
        x = torch.addmm(x, gram_update, x, beta=a)

    if transposed:
        x = x.t().contiguous()
    return x.to(dtype=orig_dtype)


def scale_generators_rms(
    A_in: Optional[torch.Tensor],
    A_out: Optional[torch.Tensor],
    w: torch.Tensor,
    lr: float,
    rms: float,
    side: str,
    eps: float = 1e-12,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Scale Lie generators so the first-order ambient update has RMS ``lr * rms``.

    Computes the tangent update ``base`` for ``side``:
        - ``"in"``:   ``W @ A_in``
        - ``"out"``:  ``A_out @ W``
        - ``"both"``: ``W @ A_in + A_out @ W``

    and rescales both generators by ``alpha = lr * rms * sqrt(m * n) / (||base||_F + eps)``.
    Because the step size is normalized by the induced update RMS, Pion works well
    without maintaining an elementwise second moment.
    """
    if side == "in":
        if A_in is None:
            raise ValueError("A_in must not be None when side='in'")
        base = w @ A_in
    elif side == "out":
        if A_out is None:
            raise ValueError("A_out must not be None when side='out'")
        base = A_out @ w
    else:
        if A_in is None or A_out is None:
            raise ValueError("Both A_in and A_out must be provided when side='both'")
        base = w @ A_in + A_out @ w

    m, n = w.shape
    fro_norm = base.float().norm(p="fro")
    alpha = float(lr) * float(rms) * math.sqrt(m * n) / (fro_norm + eps)
    scaled_in = (A_in * alpha.to(dtype=A_in.dtype)) if A_in is not None else None
    scaled_out = (A_out * alpha.to(dtype=A_out.dtype)) if A_out is not None else None
    return scaled_in, scaled_out


def adamw_step(
    p: torch.Tensor,
    g: torch.Tensor,
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    step: Union[int, torch.Tensor],
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
) -> None:
    """Apply a single-tensor decoupled AdamW update using ``float32`` state buffers.

    Used for all non-Pion parameters (1D biases/norms, embeddings, LM heads, and
    any parameters marked with ``_pion_skip = True`` or ``use_pion=False``).
    Accepts either a Python ``int`` or a 0-D ``torch.Tensor`` ``step``; passing
    a tensor avoids ``torch.compile`` recompilations on every step.
    """
    gf = g.float()
    exp_avg.mul_(beta1).add_(gf, alpha=1.0 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(gf, gf, value=1.0 - beta2)

    if isinstance(step, torch.Tensor):
        step_f = step.to(dtype=torch.float32)
        bias_correction1 = 1.0 - (beta1**step_f)
        bias_correction2 = 1.0 - (beta2**step_f)
        step_size = lr / bias_correction1
        denom = (exp_avg_sq.sqrt() / bias_correction2.sqrt()).add_(eps)
    else:
        bias_correction1 = 1.0 - beta1**step
        bias_correction2 = 1.0 - beta2**step
        step_size = lr / bias_correction1
        denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)

    if weight_decay != 0.0:
        p.data.mul_(1.0 - lr * weight_decay)

    update = (exp_avg / denom).mul_(-step_size)
    p.data.add_(update.to(dtype=p.data.dtype))
