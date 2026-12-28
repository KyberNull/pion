"""Hardware-agnostic FP8 Tensor Core acceleration via ``torch._scaled_mm``.

Uses dynamic per-tensor absmax scaling with ``float8_e4m3fn`` (``FP8_MAX = 448.0``)
and zero host-device synchronization (no ``.item()`` calls). All functions are
gated dynamically by :func:`can_use_fp8` using PyTorch/CUDA runtime capability
queries (compute capability ``>= (8, 9)``, Ada/Hopper/Blackwell), with no
GPU-model-specific hardcoding.

When Triton is available on CUDA, memory-bound quantization, transpose-quantize,
linear combination, and exact skew-symmetrization steps are fused into
single-pass Triton kernels to avoid extra HBM round-trips and
``.t().contiguous()`` copies around ``torch._scaled_mm``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ._triton_compression import TRITON_AVAILABLE, _triton_driver_ready

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

FP8_MAX: float = 448.0
"""Maximum finite representable magnitude of ``torch.float8_e4m3fn``."""


def can_use_fp8(x: torch.Tensor, min_dim: int = 256) -> bool:
    """Return True when ``torch._scaled_mm`` FP8 Tensor Core ops can run on ``x``."""
    if not x.is_cuda or x.ndim != 2:
        return False
    if not (hasattr(torch, "float8_e4m3fn") and hasattr(torch, "_scaled_mm")):
        return False
    if torch.cuda.get_device_capability(x.device) < (8, 9):
        return False
    m, n = x.shape
    if m < min_dim or n < min_dim:
        return False
    if (m % 16 != 0) or (n % 16 != 0):
        return False
    return True


def _fp8_triton_ready(x: torch.Tensor) -> bool:
    return TRITON_AVAILABLE and x.is_cuda and _triton_driver_ready()


if TRITON_AVAILABLE:

    @triton.jit
    def _quant_fp8_kernel(
        x_ptr,
        y_ptr,
        amax_ptr,
        scale_out_ptr,
        numel,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel

        amax = tl.load(amax_ptr).to(tl.float32)
        scale = tl.maximum(amax / 448.0, 1e-12)
        if pid == 0:
            tl.store(scale_out_ptr, scale)

        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        q = tl.clamp(x * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
        tl.store(y_ptr + offs, q, mask=mask)

    @triton.jit
    def _transpose_quant_fp8_kernel(
        x_ptr,
        y_ptr,
        amax_ptr,
        scale_out_ptr,
        M,
        N,
        stride_xm,
        stride_xn,
        stride_yn,
        stride_ym,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)

        amax = tl.load(amax_ptr).to(tl.float32)
        scale = tl.maximum(amax / 448.0, 1e-12)
        if pid_m == 0 and pid_n == 0:
            tl.store(scale_out_ptr, scale)

        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        q = tl.clamp(x * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
        q_t = tl.trans(q)
        mask_t = (offs_n[:, None] < N) & (offs_m[None, :] < M)
        tl.store(
            y_ptr + offs_n[:, None] * stride_yn + offs_m[None, :] * stride_ym,
            q_t,
            mask=mask_t,
        )

    @triton.jit
    def _axpby_kernel(
        a_ptr,
        b_ptr,
        out_ptr,
        numel,
        alpha,
        beta,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel

        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = (alpha * a + beta * b).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _skew_sub_kernel(
        m_ptr,
        out_ptr,
        N,
        stride_mm,
        stride_mn,
        stride_om,
        stride_on,
        scale,
        BLOCK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_m > pid_n:
            return

        offs_m = pid_m * BLOCK + tl.arange(0, BLOCK)
        offs_n = pid_n * BLOCK + tl.arange(0, BLOCK)
        mask_mn = (offs_m[:, None] < N) & (offs_n[None, :] < N)
        mask_nm = (offs_n[:, None] < N) & (offs_m[None, :] < N)

        m_ij = tl.load(
            m_ptr + offs_m[:, None] * stride_mm + offs_n[None, :] * stride_mn,
            mask=mask_mn,
            other=0.0,
        ).to(tl.float32)
        m_ji = tl.load(
            m_ptr + offs_n[:, None] * stride_mm + offs_m[None, :] * stride_mn,
            mask=mask_nm,
            other=0.0,
        ).to(tl.float32)
        s = ((m_ij - tl.trans(m_ji)) * scale).to(out_ptr.dtype.element_ty)

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            s,
            mask=mask_mn,
        )
        if pid_m != pid_n:
            tl.store(
                out_ptr + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on,
                -tl.trans(s),
                mask=mask_nm,
            )

    @triton.jit
    def _skew_add_kernel(
        bx_ptr,
        x_ptr,
        out_ptr,
        N,
        stride_bm,
        stride_bn,
        stride_xm,
        stride_xn,
        stride_om,
        stride_on,
        alpha,
        BLOCK: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        if pid_m > pid_n:
            return

        offs_m = pid_m * BLOCK + tl.arange(0, BLOCK)
        offs_n = pid_n * BLOCK + tl.arange(0, BLOCK)
        mask_mn = (offs_m[:, None] < N) & (offs_n[None, :] < N)
        mask_nm = (offs_n[:, None] < N) & (offs_m[None, :] < N)

        bx_ij = tl.load(
            bx_ptr + offs_m[:, None] * stride_bm + offs_n[None, :] * stride_bn,
            mask=mask_mn,
            other=0.0,
        ).to(tl.float32)
        x_ij = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn,
            mask=mask_mn,
            other=0.0,
        ).to(tl.float32)
        bx_ji = tl.load(
            bx_ptr + offs_n[:, None] * stride_bm + offs_m[None, :] * stride_bn,
            mask=mask_nm,
            other=0.0,
        ).to(tl.float32)
        x_ji = tl.load(
            x_ptr + offs_n[:, None] * stride_xm + offs_m[None, :] * stride_xn,
            mask=mask_nm,
            other=0.0,
        ).to(tl.float32)

        u_ij = bx_ij + alpha * x_ij
        u_ji = bx_ji + alpha * x_ji
        s = (0.5 * (u_ij - tl.trans(u_ji))).to(out_ptr.dtype.element_ty)

        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            s,
            mask=mask_mn,
        )
        if pid_m != pid_n:
            tl.store(
                out_ptr + offs_n[:, None] * stride_om + offs_m[None, :] * stride_on,
                -tl.trans(s),
                mask=mask_nm,
            )


def to_fp8_e4m3(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D tensor to contiguous row-major ``float8_e4m3fn`` with FP32 scale.

    Returns ``(x_f8, scale)`` where ``x_f8.float() * scale`` approximates ``x``.
    Performs zero host-device syncs and clamps before casting to prevent overflow
    if rounding of ``1 / scale`` pushes ``amax`` slightly above 448.
    """
    if _fp8_triton_ready(x):
        x_c = x.contiguous()
        amax = x_c.abs().amax()
        out = torch.empty_like(x_c, dtype=torch.float8_e4m3fn)
        scale = torch.empty((), device=x_c.device, dtype=torch.float32)
        numel = x_c.numel()
        grid = (triton.cdiv(numel, 1024),)
        _quant_fp8_kernel[grid](x_c, out, amax, scale, numel, BLOCK=1024, num_warps=4)
        return out, scale

    scale = (x.abs().amax().float() / FP8_MAX).clamp(min=1e-12)
    inv_scale = (1.0 / scale).to(dtype=x.dtype)
    x_scaled = x * inv_scale
    x_scaled.clamp_(-FP8_MAX, FP8_MAX)
    return x_scaled.to(dtype=torch.float8_e4m3fn).contiguous(), scale


def transpose_to_fp8_e4m3(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse transpose and ``float8_e4m3fn`` quantization: ``(M, N) -> (N, M)`` row-major."""
    if _fp8_triton_ready(x):
        M, N = x.shape
        amax = x.abs().amax()
        out = torch.empty((N, M), device=x.device, dtype=torch.float8_e4m3fn)
        scale = torch.empty((), device=x.device, dtype=torch.float32)
        grid = (triton.cdiv(M, 64), triton.cdiv(N, 64))
        _transpose_quant_fp8_kernel[grid](
            x,
            out,
            amax,
            scale,
            M,
            N,
            x.stride(0),
            x.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_M=64,
            BLOCK_N=64,
            num_warps=4,
        )
        return out, scale

    return to_fp8_e4m3(x.t().contiguous())


def fp8_axpby(
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: float,
    beta: float,
) -> torch.Tensor:
    """Compute ``alpha * a + beta * b`` in a single fused pass when Triton is ready."""
    if _fp8_triton_ready(a) and a.is_contiguous() and b.is_contiguous():
        out = torch.empty_like(a)
        numel = a.numel()
        grid = (triton.cdiv(numel, 1024),)
        _axpby_kernel[grid](a, b, out, numel, float(alpha), float(beta), BLOCK=1024, num_warps=4)
        return out
    return a.mul(alpha).add_(b, alpha=beta)


def fp8_skew_sub(m: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Compute exact skew-symmetric ``scale * (M - M^T)`` in a single fused upper-tri pass."""
    if _fp8_triton_ready(m) and m.size(0) == m.size(1):
        N = m.size(0)
        out = torch.empty_like(m)
        grid = (triton.cdiv(N, 64), triton.cdiv(N, 64))
        _skew_sub_kernel[grid](
            m,
            out,
            N,
            m.stride(0),
            m.stride(1),
            out.stride(0),
            out.stride(1),
            float(scale),
            BLOCK=64,
            num_warps=4,
        )
        return out

    out = m - m.t()
    if scale != 1.0:
        out.mul_(scale)
    return out


def fp8_skew_add(bx: torch.Tensor, x: torch.Tensor, alpha: float) -> torch.Tensor:
    """Compute exact skew-symmetric ``0.5 * (U - U^T)`` for ``U = bx + alpha * x``."""
    if _fp8_triton_ready(bx) and bx.size(0) == bx.size(1):
        N = bx.size(0)
        out = torch.empty_like(bx)
        grid = (triton.cdiv(N, 64), triton.cdiv(N, 64))
        _skew_add_kernel[grid](
            bx,
            x,
            out,
            N,
            bx.stride(0),
            bx.stride(1),
            x.stride(0),
            x.stride(1),
            out.stride(0),
            out.stride(1),
            float(alpha),
            BLOCK=64,
            num_warps=4,
        )
        return out

    out = bx.add_(x, alpha=alpha)
    return (out - out.t()).mul_(0.5)


def fp8_scaled_mm(
    a_f8: torch.Tensor,
    b_f8_colmajor: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute ``(a_f8 * scale_a) @ (b_f8_colmajor * scale_b)`` via ``torch._scaled_mm``.

    ``a_f8`` must be row-major contiguous and ``b_f8_colmajor`` must have
    ``stride(0) == 1`` (column-major, e.g., ``other_contig.t()``).
    """
    out = torch._scaled_mm(
        a_f8,
        b_f8_colmajor,
        scale_a=scale_a,
        scale_b=scale_b,
        out_dtype=out_dtype,
    )
    # Older PyTorch releases returned a (result, amax) tuple.
    return out[0] if isinstance(out, tuple) else out


def fp8_xxt(
    x_f8: torch.Tensor,
    scale_x: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Compute ``X @ X^T`` from a row-major ``float8_e4m3fn`` tensor without copies."""
    return fp8_scaled_mm(x_f8, x_f8.t(), scale_x, scale_x, out_dtype=out_dtype)


def fp8_newton_schulz_step(
    x: torch.Tensor,
    a: float,
    b: float,
    c: float,
    *,
    is_skew: bool = False,
) -> torch.Tensor:
    """Run one quintic Newton-Schulz iteration using FP8 Tensor Core GEMMs.

    Evaluates ``out = a * X + (b * G + c * G^2) @ X`` where ``G = X @ X^T``.
    When ``is_skew=True`` and ``X`` is square (``X = -X^T``), reuses ``x_f8.t()``
    with negated scale ``-scale_x`` to avoid materializing a column-major copy
    of ``X``, and anti-symmetrizes the output via a single-pass fused Triton
    kernel for bit-exact skew-symmetry.
    """
    work_dtype = x.dtype
    x_f8, sx = to_fp8_e4m3(x)
    gram = fp8_xxt(x_f8, sx, out_dtype=work_dtype)
    g_f8, sg = to_fp8_e4m3(gram)
    g2 = fp8_xxt(g_f8, sg, out_dtype=work_dtype)
    gu = fp8_axpby(g2, gram, c, b)
    gu_f8, sgu = to_fp8_e4m3(gu)

    if is_skew and x.size(0) == x.size(1):
        bx = fp8_scaled_mm(gu_f8, x_f8.t(), sgu, -sx, out_dtype=work_dtype)
        return fp8_skew_add(bx, x, a)

    x_col = x_f8.t().contiguous().t()
    bx = fp8_scaled_mm(gu_f8, x_col, sgu, sx, out_dtype=work_dtype)
    return bx.add_(x, alpha=a)


def fp8_skew_generators(
    w: torch.Tensor,
    g: torch.Tensor,
    side: str = "both",
    scale: float = 1.0,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute skew-symmetric Lie generators using fused-transpose FP8 GEMMs."""
    g_in: Optional[torch.Tensor] = None
    g_out: Optional[torch.Tensor] = None
    out_dtype = w.dtype

    if side in ("both", "in"):
        wt_f8, sw = transpose_to_fp8_e4m3(w)
        gt_f8, sg = transpose_to_fp8_e4m3(g)
        wt_g = fp8_scaled_mm(wt_f8, gt_f8.t(), sw, sg, out_dtype=out_dtype)
        g_in = fp8_skew_sub(wt_g, scale=scale)

    if side in ("both", "out"):
        w_f8, sw = to_fp8_e4m3(w)
        g_f8, sg = to_fp8_e4m3(g)
        g_wt = fp8_scaled_mm(g_f8, w_f8.t(), sg, sw, out_dtype=out_dtype)
        g_out = fp8_skew_sub(g_wt, scale=scale)

    return g_in, g_out
