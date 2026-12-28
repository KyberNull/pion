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
    or ``emerging_optimizers`` dependencies. On CUDA ``bfloat16`` inputs,
    :func:`newton_schulz` automatically accelerates symmetric ``X @ X^T`` and
    ``beta * G + alpha * (G @ G^T)`` products via autotuned Triton kernels.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import torch

from ._fp8 import (
    can_use_fp8,
    fp8_newton_schulz_step,
    fp8_scaled_mm,
    fp8_skew_generators,
    fp8_xxt,
    to_fp8_e4m3,
    transpose_to_fp8_e4m3,
)
from ._triton_symm import can_use_symm_triton, skew_addmm, symm_xxt, symm_xxt_add

DEFAULT_NS_COEFFS: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
"""Quintic Newton-Schulz coefficients matching Muon and ``pion_msign.py``."""

POLAR_EXPRESS_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)
"""Optimal 5-step Polar Express minimax quintic coefficients (Amsel et al., 2025)."""

NSCoeffs = Union[Tuple[float, float, float], Sequence[Tuple[float, float, float]]]


def skew_generators(
    w: torch.Tensor,
    g: torch.Tensor,
    side: str = "both",
    scale: float = 1.0,
    use_fp8: bool = False,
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
    or ``"both"``) and scales in-place to avoid an extra full-size allocation.
    When ``use_fp8=True`` and FP8 Tensor Cores are supported on ``w`` and ``g``,
    evaluates the underlying GEMMs via ``torch._scaled_mm``.
    """
    if use_fp8 and can_use_fp8(w) and can_use_fp8(g):
        return fp8_skew_generators(w, g, side=side, scale=scale)

    g_in: Optional[torch.Tensor] = None
    g_out: Optional[torch.Tensor] = None

    if side in ("both", "in"):
        wt_g = w.t() @ g
        g_in = wt_g - wt_g.t()
        if scale != 1.0:
            g_in.mul_(scale)

    if side in ("both", "out"):
        g_wt = g @ w.t()
        g_out = g_wt - g_wt.t()
        if scale != 1.0:
            g_out.mul_(scale)

    return g_in, g_out


def matrix_exp_truncated(
    A: torch.Tensor,
    degree: int,
    left_mult: Optional[torch.Tensor] = None,
    right_mult: Optional[torch.Tensor] = None,
    is_skew: bool = False,
    use_fp8: bool = False,
) -> torch.Tensor:
    """Return the non-identity part of the truncated Taylor series of ``exp(A)``.

    Computes ``sum_{k=1}^{degree} A^k / k!``. When ``left_mult=W`` is provided,
    computes ``W @ (exp(A) - I)`` directly via repeated right-multiplication by
    ``A``; when ``right_mult=W`` is provided, computes ``(exp(A) - I) @ W`` via
    repeated left-multiplication by ``A``.

    For ``degree == 2``:
        - When ``is_skew=True`` and either ``use_fp8=True`` (eligible for FP8
          ``torch._scaled_mm``) or symmetric Triton is eligible on ``A``, uses
          the exact identity ``A^2 = -(A A^T)`` to form ``E_delta = A - 0.5 * (A A^T)``
          on the small side, reducing ``W @ (A + 0.5 A^2)`` to **one** rectangular GEMM.
        - Otherwise fuses the second-order term into ``torch.addmm(p1, ..., alpha=0.5)``
          with zero extra clones.
    """
    if degree < 1:
        raise ValueError(f"Taylor degree must be >= 1, got {degree}")

    if degree == 2:
        if is_skew and (left_mult is not None or right_mult is not None):
            if use_fp8 and can_use_fp8(A):
                a_f8, sa = to_fp8_e4m3(A)
                e_delta = fp8_xxt(a_f8, sa, out_dtype=A.dtype)
                e_delta.mul_(-0.5).add_(A)
                if left_mult is not None:
                    if can_use_fp8(left_mult):
                        w_f8, sw = to_fp8_e4m3(left_mult)
                        et_f8, se = transpose_to_fp8_e4m3(e_delta)
                        return fp8_scaled_mm(w_f8, et_f8.t(), sw, se, out_dtype=left_mult.dtype)
                    return left_mult @ e_delta
                assert right_mult is not None
                if can_use_fp8(right_mult):
                    e_f8, se = to_fp8_e4m3(e_delta)
                    wt_f8, sw = transpose_to_fp8_e4m3(right_mult)
                    return fp8_scaled_mm(e_f8, wt_f8.t(), se, sw, out_dtype=right_mult.dtype)
                return e_delta @ right_mult
            if can_use_symm_triton(A):
                e_delta = symm_xxt(A)
                e_delta.mul_(-0.5).add_(A)
                if left_mult is not None:
                    return left_mult @ e_delta
                assert right_mult is not None
                return e_delta @ right_mult
        if left_mult is not None:
            p1 = left_mult @ A
            return torch.addmm(p1, p1, A, alpha=0.5)
        if right_mult is not None:
            p1 = A @ right_mult
            return torch.addmm(p1, A, p1, alpha=0.5)
        return torch.addmm(A, A, A, alpha=0.5)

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


def _resolve_ns_step_coeffs(coeffs: NSCoeffs, step_idx: int) -> Tuple[float, float, float]:
    """Return ``(a, b, c)`` coefficients for iteration ``step_idx``."""
    if len(coeffs) == 3 and isinstance(coeffs[0], (int, float)):
        return float(coeffs[0]), float(coeffs[1]), float(coeffs[2])  # type: ignore[arg-type]
    seq = coeffs  # type: ignore[assignment]
    if len(seq) == 0:
        raise ValueError("Per-step coeffs sequence must be non-empty.")
    chosen = seq[min(step_idx, len(seq) - 1)]
    if len(chosen) != 3:
        raise ValueError(f"Each coefficient tuple must have length 3, got {len(chosen)}")
    return float(chosen[0]), float(chosen[1]), float(chosen[2])


def newton_schulz(
    G: torch.Tensor,
    steps: int = 5,
    coeffs: NSCoeffs = DEFAULT_NS_COEFFS,
    eps: float = 1e-7,
    use_bf16: bool = True,
    use_symm_triton: bool = True,
    is_skew: bool = False,
    use_fp8: bool = False,
) -> torch.Tensor:
    """Pure PyTorch quintic Newton-Schulz iteration for matrix sign (polar factor).

    Each step applies the odd polynomial ``X <- a X + b (X X^T) X + c (X X^T)^2 X``
    after Frobenius normalization. Because the polynomial is odd, skew-symmetry is
    preserved exactly in real arithmetic: if ``G^T = -G``, then ``output^T = -output``
    up to floating-point rounding.

    Supports both fixed ``(a, b, c)`` triples (standard Muon) and per-step
    coefficient sequences such as :data:`POLAR_EXPRESS_COEFFS`. When ``use_fp8=True``
    and FP8 Tensor Cores are supported on ``G``, runs each step via
    :func:`fp8_newton_schulz_step` (``torch._scaled_mm``). Otherwise, on CUDA
    ``bfloat16`` matrices of size ``>= 512``, uses symmetric Triton kernels for
    ``X @ X^T`` and ``b * G + c * (G @ G^T)`` — and when ``is_skew=True`` on a
    square skew-symmetric generator, also accelerates the 3rd GEMM
    ``a * X + B @ X`` with :func:`skew_addmm` while enforcing bit-exact
    skew-symmetry (``U + U^T == 0``) on every iteration.
    """
    if G.ndim != 2:
        raise ValueError(f"newton_schulz expects a 2D matrix, got shape {tuple(G.shape)}")
    if steps < 1 or steps >= 100:
        raise ValueError(f"ns_steps must be in [1, 99], got {steps}")

    orig_dtype = G.dtype
    work_dtype = torch.bfloat16 if (use_bf16 and G.device.type == "cuda") else orig_dtype
    x = G.to(dtype=work_dtype)

    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.t().contiguous()

    norm = x.norm().clamp(min=eps)
    x = x / norm

    if use_fp8 and can_use_fp8(x):
        for step_idx in range(steps):
            a, b, c = _resolve_ns_step_coeffs(coeffs, step_idx)
            x = fp8_newton_schulz_step(x, a, b, c, is_skew=is_skew)
    elif use_symm_triton and can_use_symm_triton(x):
        m = x.size(0)
        gram_buf = torch.empty((m, m), device=x.device, dtype=x.dtype)
        gu_buf = torch.empty((m, m), device=x.device, dtype=x.dtype)
        use_skew_3rd = is_skew and (m == x.size(1))
        x_next = torch.empty_like(x) if use_skew_3rd else None
        for step_idx in range(steps):
            a, b, c = _resolve_ns_step_coeffs(coeffs, step_idx)
            symm_xxt(x, out=gram_buf)
            symm_xxt_add(gram_buf, beta=b, alpha=c, out=gu_buf)
            if use_skew_3rd:
                assert x_next is not None
                skew_addmm(x, gu_buf, beta=a, out=x_next)
                x, x_next = x_next, x
            else:
                x = torch.addmm(x, gu_buf, x, beta=a)
    else:
        for step_idx in range(steps):
            a, b, c = _resolve_ns_step_coeffs(coeffs, step_idx)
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
