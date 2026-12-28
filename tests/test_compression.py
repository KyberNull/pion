"""Tests for optional Gefen-inspired state compression."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from pion import Pion
from pion._compression import (
    build_codebook,
    dequantize_tensor,
    find_period_by_block_variance,
    normalize_by_block,
    pack_uint4,
    quantize_tensor,
    resolve_scale_period,
    unpack_uint4,
)


def _state_nbytes(state: dict) -> int:
    total = 0
    for pstate in state.values():
        for v in pstate.values():
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
    return total


def test_find_period_recovers_synthetic_block_structure() -> None:
    torch.manual_seed(0)
    true_period = 64
    num_blocks = 32
    # Construct squared gradients with sharp jumps between blocks of length 64
    block_scales = torch.exp(torch.linspace(-4.0, 4.0, num_blocks))
    block_scales = block_scales[torch.randperm(num_blocks)]
    sq_grad = block_scales.unsqueeze(1).expand(num_blocks, true_period).reshape(-1).clone()
    sq_grad = sq_grad * (1.0 + 0.05 * torch.rand_like(sq_grad))

    detected = find_period_by_block_variance(sq_grad, input_is_squared=True)
    assert detected == true_period


def test_quantize_dequantize_round_trip() -> None:
    torch.manual_seed(1)
    x = torch.randn(64, 64)
    period = resolve_scale_period(x.numel(), 1)
    norm, _ = normalize_by_block(x, period)
    cb = build_codebook(norm, num_levels=256)

    assert cb.shape == (256,)
    assert cb.dtype == torch.float32
    assert bool((cb[1:] >= cb[:-1]).all())

    idx, scales = quantize_tensor(x, period, cb)
    assert idx.dtype == torch.uint8
    assert scales.dtype == torch.float32

    recon = dequantize_tensor(idx, scales, cb, x.shape, x.dtype)
    rel_err = float((recon - x).norm().item() / x.norm().item())
    assert rel_err < 0.05


@pytest.mark.parametrize(
    "momentum,use_second",
    [
        ("transported_ambient_ambient", False),
        ("transported_ambient_ambient", True),
        ("msign", False),
        ("lie_lie", False),
        ("lie_lie", True),
    ],
)
def test_compress_state_memory_reduction_and_parity(momentum: str, use_second: bool) -> None:
    torch.manual_seed(2)
    w0 = torch.randn(256, 256)
    g = torch.randn(256, 256)

    p_fp32 = nn.Parameter(w0.clone())
    p_comp = nn.Parameter(w0.clone())

    opt_fp32 = Pion(
        [p_fp32],
        lr=1e-2,
        momentum=momentum,
        use_second_momentum=use_second,
        compress_state=False,
        ns_use_bf16=False,
    )
    opt_comp = Pion(
        [p_comp],
        lr=1e-2,
        momentum=momentum,
        use_second_momentum=use_second,
        compress_state=True,
        ns_use_bf16=False,
    )

    for _ in range(3):
        p_fp32.grad = g.clone()
        p_comp.grad = g.clone()
        opt_fp32.step()
        opt_comp.step()

    bytes_fp32 = _state_nbytes(opt_fp32.state)
    bytes_comp = _state_nbytes(opt_comp.state)
    ratio = bytes_fp32 / bytes_comp

    # Expect ~3.5x-4x compression for 1st-moment-only, >4x with block-shared 2nd moment
    assert ratio > (4.0 if use_second else 3.5), f"ratio={ratio:.2f}"

    # Direction of updates should stay closely aligned.
    # Note: for i.i.d. Gaussian gradients with no block structure, block-shared 2nd moment
    # averages out elementwise |g| fluctuations (theoretical cos_sim ~ sqrt(2/pi) ~= 0.798).
    d_fp32 = (p_fp32.data - w0).reshape(-1)
    d_comp = (p_comp.data - w0).reshape(-1)
    cos_sim = float(torch.nn.functional.cosine_similarity(d_fp32, d_comp, dim=0).item())
    min_cos = 0.75 if use_second else 0.99
    assert cos_sim > min_cos, f"cos_sim={cos_sim:.4f}"


def test_compress_state_block_structured_second_moment_parity() -> None:
    torch.manual_seed(4)
    w0 = torch.randn(128, 128)
    # Build gradients with strong blockwise magnitude structure (Gefen's assumption)
    num_blocks = 128 * 128 // 64
    block_scales = torch.exp(torch.linspace(-3.0, 3.0, num_blocks))[torch.randperm(num_blocks)]
    signs = torch.sign(torch.randn(num_blocks, 64))
    signs[signs == 0] = 1.0
    g = (block_scales.unsqueeze(1) * signs * (1.0 + 0.05 * torch.rand(num_blocks, 64))).reshape(
        128, 128
    )

    p_fp32 = nn.Parameter(w0.clone())
    p_comp = nn.Parameter(w0.clone())
    opt_fp32 = Pion(
        [p_fp32],
        lr=1e-2,
        momentum="transported_ambient_ambient",
        use_second_momentum=True,
        compress_state=False,
    )
    opt_comp = Pion(
        [p_comp],
        lr=1e-2,
        momentum="transported_ambient_ambient",
        use_second_momentum=True,
        compress_state=True,
    )
    for _ in range(3):
        p_fp32.grad = g.clone()
        p_comp.grad = g.clone()
        opt_fp32.step()
        opt_comp.step()

    d_fp32 = (p_fp32.data - w0).reshape(-1)
    d_comp = (p_comp.data - w0).reshape(-1)
    cos_sim = float(torch.nn.functional.cosine_similarity(d_fp32, d_comp, dim=0).item())
    assert cos_sim > 0.99, f"cos_sim={cos_sim:.4f}"


@pytest.mark.parametrize("momentum", ["lie_lie", "transported_ambient_ambient", "msign"])
def test_compressed_state_dict_round_trip(momentum: str) -> None:
    torch.manual_seed(3)
    m1 = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16))
    m2 = copy.deepcopy(m1)

    opt1 = Pion(
        m1.parameters(),
        lr=1e-2,
        momentum=momentum,
        use_second_momentum=True,
        compress_state=True,
        ns_use_bf16=False,
    )
    for _ in range(2):
        x = torch.randn(8, 32)
        m1(x).pow(2).mean().backward()
        opt1.step()
        opt1.zero_grad(set_to_none=True)

    m2.load_state_dict(copy.deepcopy(m1.state_dict()))
    opt2 = Pion(
        m2.parameters(),
        lr=1e-2,
        momentum=momentum,
        use_second_momentum=True,
        compress_state=True,
        ns_use_bf16=False,
    )
    opt2.load_state_dict(copy.deepcopy(opt1.state_dict()))

    for _ in range(2):
        x = torch.randn(8, 32)
        m1(x).pow(2).mean().backward()
        m2(x).pow(2).mean().backward()
        opt1.step()
        opt2.step()
        opt1.zero_grad(set_to_none=True)
        opt2.zero_grad(set_to_none=True)

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("numel", [16, 17, 221, 256])
def test_pack_unpack_uint4_round_trip(numel: int) -> None:
    torch.manual_seed(10)
    idx = torch.randint(0, 16, (numel,), dtype=torch.uint8)
    idx[: min(16, numel)] = torch.arange(min(16, numel), dtype=torch.uint8)

    packed = pack_uint4(idx)
    assert packed.dtype == torch.uint8
    assert packed.numel() == (numel + 1) // 2

    unpacked = unpack_uint4(packed, numel)
    assert unpacked.dtype == torch.uint8
    assert torch.equal(unpacked, idx)


def test_4bit_stochastic_rounding_is_unbiased() -> None:
    torch.manual_seed(11)
    x = torch.randn(32, 32)
    period = resolve_scale_period(x.numel(), 1, fallback_block_size=64)
    norm, _ = normalize_by_block(x, period)
    cb = build_codebook(norm, num_levels=16)
    assert cb.shape == (16,)

    acc = torch.zeros_like(x)
    trials = 200
    for _ in range(trials):
        packed, scales = quantize_tensor(x, period, cb, bits=4, stochastic_rounding=True)
        acc.add_(dequantize_tensor(packed, scales, cb, x.shape, torch.float32, bits=4))
    mean_recon = acc / trials
    assert float((mean_recon - x).abs().mean().item()) < 0.03


@pytest.mark.parametrize(
    "momentum,min_cos",
    [
        ("msign", 0.95),
        ("lie_lie", 0.95),
        ("transported_ambient_ambient", 0.90),
    ],
)
def test_4bit_compress_state_memory_and_alignment(momentum: str, min_cos: float) -> None:
    torch.manual_seed(12)
    w0 = torch.randn(256, 256)
    g = torch.randn(256, 256)
    s0 = torch.linalg.svdvals(w0)

    p_fp32 = nn.Parameter(w0.clone())
    p_4bit = nn.Parameter(w0.clone())

    opt_fp32 = Pion(
        [p_fp32],
        lr=1e-2,
        momentum=momentum,
        use_second_momentum=False,
        compress_state=False,
        ns_use_bf16=False,
    )
    opt_4bit = Pion(
        [p_4bit],
        lr=1e-2,
        momentum=momentum,
        use_second_momentum=False,
        compress_state=True,
        compress_bits=4,
        ns_use_bf16=False,
    )

    for _ in range(3):
        p_fp32.grad = g.clone()
        p_4bit.grad = g.clone()
        opt_fp32.step()
        opt_4bit.step()

    ratio = _state_nbytes(opt_fp32.state) / _state_nbytes(opt_4bit.state)
    assert ratio > 6.5, f"Expected >6.5x 4-bit compression, got {ratio:.2f}x"

    d_fp32 = (p_fp32.data - w0).reshape(-1)
    d_4bit = (p_4bit.data - w0).reshape(-1)
    cos_sim = float(torch.nn.functional.cosine_similarity(d_fp32, d_4bit, dim=0).item())
    assert cos_sim > min_cos, f"{momentum} 4-bit cos_sim={cos_sim:.4f}"

    if momentum == "lie_lie":
        s_after = torch.linalg.svdvals(p_4bit.data)
        rel_spec_err = float((s_after - s0).norm().item() / s0.norm().item())
        assert rel_spec_err < 1e-4, f"lie_lie 4-bit spectral drift={rel_spec_err:.2e}"


def test_codebook_refresh_and_odd_matrix_4bit() -> None:
    torch.manual_seed(13)
    p = nn.Parameter(torch.randn(17, 13))
    opt = Pion(
        [p],
        lr=1e-2,
        momentum="msign",
        compress_state=True,
        compress_bits=4,
        codebook_refresh_interval=2,
        ns_use_bf16=False,
    )
    for _ in range(4):
        p.grad = torch.randn(17, 13)
        opt.step()
    assert torch.isfinite(p.data).all()


@pytest.mark.parametrize("bits", [4, 8])
def test_load_state_dict_preserves_bf16_param_state_dtypes_without_warning(bits: int) -> None:
    import warnings

    torch.manual_seed(14)
    p1 = nn.Parameter(torch.randn(64, 64, dtype=torch.bfloat16))
    p2 = nn.Parameter(p1.data.clone())

    opt1 = Pion(
        [p1],
        lr=1e-2,
        momentum="msign",
        compress_state=True,
        compress_bits=bits,
        ns_use_bf16=False,
    )
    p1.grad = torch.randn(64, 64, dtype=torch.bfloat16)
    opt1.step()

    opt2 = Pion(
        [p2],
        lr=1e-2,
        momentum="msign",
        compress_state=True,
        compress_bits=bits,
        ns_use_bf16=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        opt2.load_state_dict(copy.deepcopy(opt1.state_dict()))

    future_warnings = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert not future_warnings, f"Unexpected FutureWarning: {future_warnings}"

    st = opt2.state[p2]
    assert st["main_exp_avg_g_q"].dtype == torch.uint8
    assert st["main_exp_avg_g_scale"].dtype == torch.float32
    assert st["main_exp_avg_g_codebook"].dtype == torch.float32


@pytest.mark.parametrize("bits,sr", [(8, False), (4, False), (4, True)])
def test_torch_compile_quantize_dequantize_fullgraph(bits: int, sr: bool) -> None:
    torch.manual_seed(15)
    x = torch.randn(32, 32)
    period = resolve_scale_period(x.numel(), 1, fallback_block_size=64)
    norm, _ = normalize_by_block(x, period)
    cb = build_codebook(norm, num_levels=1 << bits)

    q_fn = torch.compile(quantize_tensor, fullgraph=True, backend="aot_eager")
    dq_fn = torch.compile(dequantize_tensor, fullgraph=True, backend="aot_eager")

    packed_c, scales_c = q_fn(x, period, cb, bits=bits, stochastic_rounding=sr)
    recon_c = dq_fn(packed_c, scales_c, cb, x.shape, torch.float32, bits=bits)
    assert packed_c.dtype == torch.uint8
    assert scales_c.dtype == torch.float32
    assert torch.isfinite(recon_c).all()

    if not sr:
        packed_e, scales_e = quantize_tensor(x, period, cb, bits=bits, stochastic_rounding=False)
        recon_e = dequantize_tensor(packed_e, scales_e, cb, x.shape, torch.float32, bits=bits)
        assert torch.equal(packed_c, packed_e)
        assert torch.allclose(scales_c, scales_e)
        assert torch.allclose(recon_c, recon_e)


@pytest.mark.parametrize("bits", [4, 8])
def test_triton_quantize_dequantize_parity(bits: int) -> None:
    from pion._triton_compression import (
        TRITON_AVAILABLE,
        fused_dequantize_triton,
        fused_quantize_triton,
    )

    if not (torch.cuda.is_available() and TRITON_AVAILABLE):
        pytest.skip("CUDA + Triton required")

    torch.manual_seed(20)
    x = torch.randn(64, 64, device="cuda", dtype=torch.float32)
    period = 64
    norm, _ = normalize_by_block(x, period)
    cb = build_codebook(norm, num_levels=1 << bits)

    idx_ref, sc_ref = quantize_tensor(x, period, cb, bits=bits, stochastic_rounding=False)
    idx_tri, sc_tri = fused_quantize_triton(x, period, cb, bits=bits, stochastic_rounding=False)
    assert torch.allclose(sc_tri, sc_ref, atol=1e-6, rtol=1e-6)
    assert torch.equal(idx_tri, idx_ref)

    dq_ref = dequantize_tensor(idx_ref, sc_ref, cb, x.shape, torch.float32, bits=bits)
    dq_tri = fused_dequantize_triton(idx_tri, sc_tri, cb, x.shape, torch.float32, bits=bits)
    assert torch.allclose(dq_tri, dq_ref, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("bits", [4, 8])
def test_triton_fused_ema_quantize_parity(bits: int) -> None:
    from pion._triton_compression import TRITON_AVAILABLE, fused_ema_quantize_triton

    if not (torch.cuda.is_available() and TRITON_AVAILABLE):
        pytest.skip("CUDA + Triton required")

    torch.manual_seed(21)
    g1 = torch.randn(64, 64, device="cuda", dtype=torch.float32)
    g2 = torch.randn(64, 64, device="cuda", dtype=torch.float32)
    period = 64
    beta1 = 0.9
    norm, _ = normalize_by_block(g1, period)
    cb = build_codebook(norm, num_levels=1 << bits)

    # Pure-PyTorch reference (2 steps)
    m_ref = (1.0 - beta1) * g1
    idx_ref, sc_ref = quantize_tensor(m_ref, period, cb, bits=bits, stochastic_rounding=False)
    m_prev = dequantize_tensor(idx_ref, sc_ref, cb, g1.shape, torch.float32, bits=bits)
    m_ref2 = beta1 * m_prev + (1.0 - beta1) * g2
    idx_ref2, sc_ref2 = quantize_tensor(m_ref2, period, cb, bits=bits, stochastic_rounding=False)
    out_ref2 = dequantize_tensor(idx_ref2, sc_ref2, cb, g1.shape, torch.float32, bits=bits)

    # Triton fused path (2 steps)
    packed_len = (g1.numel() + 1) // 2 if bits == 4 else g1.numel()
    idx_tri = torch.empty(packed_len, device="cuda", dtype=torch.uint8)
    sc_tri = torch.empty(g1.numel() // period, device="cuda", dtype=torch.float32)
    out_tri = torch.empty_like(g1)

    fused_ema_quantize_triton(
        idx_tri,
        sc_tri,
        cb,
        g1,
        beta1,
        out_tri,
        period=period,
        bits=bits,
        is_init=True,
        stochastic_rounding=False,
    )
    fused_ema_quantize_triton(
        idx_tri,
        sc_tri,
        cb,
        g2,
        beta1,
        out_tri,
        period=period,
        bits=bits,
        is_init=False,
        stochastic_rounding=False,
    )

    assert torch.allclose(sc_tri, sc_ref2, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_tri, out_ref2, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("m", [512, 1024])
def test_triton_symm_xxt_and_add_parity(m: int) -> None:
    from pion._triton_symm import can_use_symm_triton, symm_xxt, symm_xxt_add

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    torch.manual_seed(22)
    x = torch.randn(m, m, device="cuda", dtype=torch.bfloat16)
    x = 0.5 * (x - x.t())
    x = x / x.norm()
    if not can_use_symm_triton(x):
        pytest.skip("Symmetric Triton unavailable")

    gram_ref = x @ x.t()
    gram_tri = symm_xxt(x)
    assert torch.allclose(gram_tri, gram_ref, atol=1e-3, rtol=1e-2)
    assert torch.allclose(gram_tri, gram_tri.t(), atol=0.0, rtol=0.0)

    b, c = -4.7750, 2.0315
    gu_ref = torch.addmm(gram_ref, gram_ref, gram_ref, beta=b, alpha=c)
    gu_tri = symm_xxt_add(gram_ref, beta=b, alpha=c)
    assert torch.allclose(gu_tri, gu_ref, atol=1e-3, rtol=1e-2)
    assert torch.allclose(gu_tri, gu_tri.t(), atol=0.0, rtol=0.0)

    from pion._triton_symm import skew_addmm

    a = 3.4445
    out_ref = torch.addmm(x, gu_tri, x, beta=a)
    out_tri = skew_addmm(x, gu_tri, beta=a)
    assert torch.allclose(out_tri, out_ref, atol=1e-3, rtol=1e-2)
    assert torch.allclose(out_tri + out_tri.t(), torch.zeros_like(out_tri), atol=0.0, rtol=0.0)


def test_matrix_exp_truncated_skew_shortcut_gpu_parity() -> None:
    from pion._functional import matrix_exp_truncated
    from pion._triton_symm import can_use_symm_triton

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    torch.manual_seed(23)
    w = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    a = 0.01 * (a - a.t())
    if not can_use_symm_triton(a):
        pytest.skip("Symmetric Triton unavailable")

    ref_l = matrix_exp_truncated(a, degree=2, left_mult=w, is_skew=False)
    got_l = matrix_exp_truncated(a, degree=2, left_mult=w, is_skew=True)
    assert torch.allclose(got_l, ref_l, atol=5e-3, rtol=2e-2)

    ref_r = matrix_exp_truncated(a, degree=2, right_mult=w.t(), is_skew=False)
    got_r = matrix_exp_truncated(a, degree=2, right_mult=w.t(), is_skew=True)
    assert torch.allclose(got_r, ref_r, atol=5e-3, rtol=2e-2)


def test_fp8_newton_schulz_and_pion_gpu_parity() -> None:
    from pion._fp8 import can_use_fp8
    from pion._functional import newton_schulz

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    torch.manual_seed(24)
    g = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
    g = 0.5 * (g - g.t())
    if not can_use_fp8(g):
        pytest.skip("FP8 Tensor Cores unavailable on this GPU")

    u_ref = newton_schulz(g, steps=3, is_skew=True, use_fp8=False)
    u_fp8 = newton_schulz(g, steps=3, is_skew=True, use_fp8=True)
    cos_sim = float(
        torch.nn.functional.cosine_similarity(
            u_ref.float().reshape(-1), u_fp8.float().reshape(-1), dim=0
        ).item()
    )
    assert cos_sim > 0.98, f"FP8 NS cos_sim={cos_sim:.4f}"
    assert torch.allclose(u_fp8 + u_fp8.t(), torch.zeros_like(u_fp8), atol=0.0, rtol=0.0)

    w0 = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16)
    s0 = torch.linalg.svdvals(w0.float())
    p = nn.Parameter(w0.clone())
    opt = Pion(
        [p],
        lr=5e-3,
        momentum="msign",
        update_side="min",
        ns_mode="polar_express",
        ns_steps=3,
        ns_use_bf16=True,
        use_fp8=True,
    )
    for _ in range(3):
        p.grad = torch.randn_like(p)
        opt.step()

    assert torch.isfinite(p.data).all()
    s_after = torch.linalg.svdvals(p.data.float())
    rel_err = float((s_after - s0).norm().item() / s0.norm().item())
    assert rel_err < 1e-3, f"FP8 Pion spectral drift={rel_err:.2e}"
