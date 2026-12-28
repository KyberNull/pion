"""Tests for pure-PyTorch Pion optimizer and mathematical invariants."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn

from pion import Pion, PionOrthoExp, route_to_adamw_by_name, tag_parameters_for_pion
from pion._functional import (
    matrix_exp_truncated,
    matrix_exp_truncated_identity,
    newton_schulz,
    skew_generators,
)


def _ref_matrix_exp_truncated(
    A: torch.Tensor,
    degree: int,
    left_mult: torch.Tensor | None = None,
    right_mult: torch.Tensor | None = None,
) -> torch.Tensor:
    powers = A.clone()
    if left_mult is not None:
        powers = left_mult @ powers
    if right_mult is not None:
        powers = powers @ right_mult
    out = powers.clone()
    for i in range(2, degree + 1):
        if right_mult is not None:
            powers = A @ powers / i
        else:
            powers = powers @ A / i
        out.add_(powers)
    return out


def _ref_scale_rms(
    A_in: torch.Tensor,
    A_out: torch.Tensor,
    w: torch.Tensor,
    lr: float,
    rms: float,
    side: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    if side == "in":
        base = w @ A_in
    elif side == "out":
        base = A_out @ w
    else:
        base = w @ A_in + A_out @ w
    m, n = w.shape
    alpha = lr * rms * math.sqrt(m * n) / (base.norm(p="fro") + 1e-12)
    return alpha * A_in, alpha * A_out


@pytest.mark.parametrize("use_second", [False, True])
@pytest.mark.parametrize("side", ["both", "alternate", "in", "out"])
def test_lie_lie_parity_with_megatron_reference(use_second: bool, side: str) -> None:
    torch.manual_seed(0)
    w0 = torch.randn(16, 12)
    grads = [torch.randn(16, 12) for _ in range(4)]

    lr, beta1, beta2, eps, rms, degree = 1e-2, 0.9, 0.999, 1e-8, 0.2, 2
    p = nn.Parameter(w0.clone())
    opt = Pion(
        [p],
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
        momentum="lie_lie",
        use_second_momentum=use_second,
        update_side=side,
        scaling="rms",
        rms=rms,
        degree=degree,
    )

    # Reference implementation mirroring megatron-lm/.../pion.py
    w_ref = w0.clone()
    m_in = torch.zeros(12, 12)
    m_out = torch.zeros(16, 16)
    v_in = torch.zeros(12, 12)
    v_out = torch.zeros(16, 16)

    for step_idx, g in enumerate(grads, start=1):
        p.grad = g.clone()
        opt.step()

        wt_g = w_ref.t() @ g
        g_in = wt_g - wt_g.t()
        g_wt = g @ w_ref.t()
        g_out = g_wt - g_wt.t()
        m_in = beta1 * m_in + (1 - beta1) * g_in
        m_out = beta1 * m_out + (1 - beta1) * g_out
        if use_second:
            v_in = beta2 * v_in + (1 - beta2) * g_in.square()
            v_out = beta2 * v_out + (1 - beta2) * g_out.square()
            A_in = -(m_in / (v_in.sqrt() + eps))
            A_out = -(m_out / (v_out.sqrt() + eps))
        else:
            A_in = -m_in
            A_out = -m_out

        eff_side = ("in" if step_idx % 2 == 1 else "out") if side == "alternate" else side
        s_in, s_out = _ref_scale_rms(A_in, A_out, w_ref, lr, rms, eff_side)
        if eff_side in ("both", "in"):
            w_ref = w_ref + _ref_matrix_exp_truncated(s_in, degree, left_mult=w_ref)
        if eff_side in ("both", "out"):
            w_ref = w_ref + _ref_matrix_exp_truncated(s_out, degree, right_mult=w_ref)

        assert torch.allclose(p.data, w_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("use_second", [False, True])
@pytest.mark.parametrize("side", ["both", "alternate", "in", "out"])
def test_transported_ambient_parity_with_megatron_reference(use_second: bool, side: str) -> None:
    torch.manual_seed(1)
    w0 = torch.randn(14, 10)
    grads = [torch.randn(14, 10) for _ in range(4)]

    lr, beta1, beta2, eps, rms, degree = 1e-2, 0.9, 0.999, 1e-8, 0.2, 2
    p = nn.Parameter(w0.clone())
    opt = Pion(
        [p],
        lr=lr,
        betas=(beta1, beta2),
        eps=eps,
        momentum="transported_ambient_ambient",
        use_second_momentum=use_second,
        update_side=side,
        scaling="rms",
        rms=rms,
        degree=degree,
    )

    w_ref = w0.clone()
    m = torch.zeros_like(w0)
    v = torch.zeros_like(w0)

    for step_idx, g in enumerate(grads, start=1):
        p.grad = g.clone()
        opt.step()

        m = beta1 * m + (1 - beta1) * g
        if use_second:
            v = beta2 * v + (1 - beta2) * m.square()
            tilde_g = m / (v.sqrt() + eps)
        else:
            tilde_g = m

        eff_side = ("in" if step_idx % 2 == 1 else "out") if side == "alternate" else side
        if eff_side == "in":
            wt_g = w_ref.t() @ tilde_g
            A_in = -(wt_g - wt_g.t())
            A_out = torch.zeros(14, 14)
        elif eff_side == "out":
            g_wt = tilde_g @ w_ref.t()
            A_out = -(g_wt - g_wt.t())
            A_in = torch.zeros(10, 10)
        else:
            wt_g = w_ref.t() @ tilde_g
            A_in = -(wt_g - wt_g.t())
            g_wt = tilde_g @ w_ref.t()
            A_out = -(g_wt - g_wt.t())

        s_in, s_out = _ref_scale_rms(A_in, A_out, w_ref, lr, rms, eff_side)
        if eff_side == "in":
            E_in = matrix_exp_truncated_identity(s_in, degree)
            w_ref = w_ref @ E_in
            m = m @ E_in
        elif eff_side == "out":
            E_out = matrix_exp_truncated_identity(s_out, degree)
            w_ref = E_out @ w_ref
            m = E_out @ m
        else:
            w_ref = w_ref + _ref_matrix_exp_truncated(s_in, degree, left_mult=w_ref)
            w_ref = w_ref + _ref_matrix_exp_truncated(s_out, degree, right_mult=w_ref)
            m = m + _ref_matrix_exp_truncated(s_in, degree, left_mult=m)
            m = m + _ref_matrix_exp_truncated(s_out, degree, right_mult=m)

        assert torch.allclose(p.data, w_ref, atol=1e-5, rtol=1e-5)


def test_msign_ortho_exp_parity_with_reference() -> None:
    torch.manual_seed(2)
    w0 = torch.randn(12, 8)
    grads = [torch.randn(12, 8) for _ in range(4)]

    lr, beta1, lam, ns_steps, degree = 5e-3, 0.9, 1.0, 5, 2
    p = nn.Parameter(w0.clone())
    opt = PionOrthoExp(
        [p],
        lr=lr,
        betas=(beta1, 0.999),
        msign_lambda=lam,
        ns_steps=ns_steps,
        degree=degree,
        ns_use_bf16=False,
    )

    w_ref = w0.clone()
    g_ema = torch.zeros_like(w0)
    eta = lr * lam
    for step_idx, g in enumerate(grads, start=1):
        p.grad = g.clone()
        opt.step()

        g_ema = beta1 * g_ema + (1 - beta1) * g
        if step_idx % 2 == 1:
            gi = w_ref.t() @ g_ema
            skew_in = 0.5 * (gi - gi.t())
            u_in = newton_schulz(skew_in, steps=ns_steps, use_bf16=False)
            w_ref = w_ref + _ref_matrix_exp_truncated(-eta * u_in, degree, left_mult=w_ref)
        else:
            go = g_ema @ w_ref.t()
            skew_out = 0.5 * (go - go.t())
            u_out = newton_schulz(skew_out, steps=ns_steps, use_bf16=False)
            w_ref = w_ref + _ref_matrix_exp_truncated(-eta * u_out, degree, right_mult=w_ref)

        assert torch.allclose(p.data, w_ref, atol=1e-5, rtol=1e-5)


def test_skew_symmetry_invariants() -> None:
    torch.manual_seed(3)
    w = torch.randn(16, 10)
    g = torch.randn(16, 10)
    g_in, g_out = skew_generators(w, g, side="both")
    assert g_in is not None and g_out is not None
    assert torch.allclose(g_in + g_in.t(), torch.zeros_like(g_in), atol=1e-5)
    assert torch.allclose(g_out + g_out.t(), torch.zeros_like(g_out), atol=1e-5)

    u_in = newton_schulz(g_in, steps=5, use_bf16=False)
    assert torch.allclose(u_in + u_in.t(), torch.zeros_like(u_in), atol=1e-4)

    with pytest.raises(ValueError):
        matrix_exp_truncated(g_in, degree=0)


@pytest.mark.parametrize("momentum", ["lie_lie", "transported_ambient_ambient", "msign"])
def test_spectrum_preservation_improves_with_degree(momentum: str) -> None:
    torch.manual_seed(4)
    w0 = torch.randn(20, 16)
    s0 = torch.linalg.svdvals(w0)
    grads = [torch.randn(20, 16) for _ in range(5)]

    errs = {}
    for degree in (2, 4):
        p = nn.Parameter(w0.clone())
        opt = Pion(
            [p],
            lr=0.5 if momentum != "msign" else 0.05,
            momentum=momentum,
            update_side="in",
            scaling="rms" if momentum != "msign" else "none",
            degree=degree,
            ns_use_bf16=False,
        )
        for g in grads:
            p.grad = g.clone()
            opt.step()
        s1 = torch.linalg.svdvals(p.data)
        errs[degree] = float((s1 - s0).norm().item() / s0.norm().item())

    assert errs[4] < errs[2]
    assert errs[4] < 1e-2


def test_auto_routing_adamw_for_1d_and_embeddings() -> None:
    class TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(32, 16)
            self.norm = nn.LayerNorm(16)
            self.proj = nn.Linear(16, 16)
            self.lm_head = nn.Linear(16, 32, bias=False)

    model = TinyLM()
    tag_parameters_for_pion(model)
    assert route_to_adamw_by_name("embed_tokens.weight")
    assert route_to_adamw_by_name("lm_head.weight")
    assert not route_to_adamw_by_name("proj.weight")

    opt = Pion(model.parameters(), lr=1e-3)
    pion_ids = {id(p) for g in opt.param_groups if g["use_pion"] for p in g["params"]}
    adamw_ids = {id(p) for g in opt.param_groups if not g["use_pion"] for p in g["params"]}

    assert id(model.proj.weight) in pion_ids
    assert id(model.proj.bias) in adamw_ids
    assert id(model.norm.weight) in adamw_ids
    assert id(model.norm.bias) in adamw_ids
    assert id(model.embed_tokens.weight) in adamw_ids
    assert id(model.lm_head.weight) in adamw_ids


def test_per_head_tagging_and_update() -> None:
    class TinyAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.q_proj = nn.Linear(16, 16, bias=False)
            self.k_proj = nn.Linear(16, 8, bias=False)
            self.v_proj = nn.Linear(16, 8, bias=False)
            self.o_proj = nn.Linear(16, 16, bias=False)

    torch.manual_seed(5)
    model = TinyAttn()
    tag_parameters_for_pion(model, head_dim=8)
    s_q0 = [torch.linalg.svdvals(model.q_proj.weight[i : i + 8]) for i in (0, 8)]

    opt = Pion(model.parameters(), lr=1e-2, momentum="lie_lie", update_side="in", degree=4)
    for _ in range(3):
        x = torch.randn(4, 16)
        loss = (
            (model.o_proj(model.q_proj(x)) + model.k_proj(x).sum() + model.v_proj(x).sum())
            .pow(2)
            .mean()
        )
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    # Each 8x16 head block preserves its own spectrum
    for idx, start in enumerate((0, 8)):
        s_after = torch.linalg.svdvals(model.q_proj.weight[start : start + 8])
        assert torch.allclose(s_after, s_q0[idx], atol=1e-3, rtol=1e-3)
    assert "h0_lie_m_in" in opt.state[model.q_proj.weight]
    assert "h1_lie_m_in" in opt.state[model.q_proj.weight]
    assert "main_lie_m_in" in opt.state[model.o_proj.weight]


@pytest.mark.parametrize("momentum", ["lie_lie", "transported_ambient_ambient", "msign"])
def test_state_dict_round_trip(momentum: str) -> None:
    torch.manual_seed(6)
    m1 = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 8))
    m2 = copy.deepcopy(m1)

    opt1 = Pion(
        m1.parameters(), lr=1e-2, momentum=momentum, use_second_momentum=True, ns_use_bf16=False
    )
    for _ in range(2):
        x = torch.randn(6, 12)
        m1(x).pow(2).mean().backward()
        opt1.step()
        opt1.zero_grad(set_to_none=True)

    m2.load_state_dict(copy.deepcopy(m1.state_dict()))
    sd = copy.deepcopy(opt1.state_dict())
    opt2 = Pion(
        m2.parameters(), lr=1e-2, momentum=momentum, use_second_momentum=True, ns_use_bf16=False
    )
    opt2.load_state_dict(sd)

    for _ in range(3):
        x = torch.randn(6, 12)
        m1(x).pow(2).mean().backward()
        m2(x).pow(2).mean().backward()
        opt1.step()
        opt2.step()
        opt1.zero_grad(set_to_none=True)
        opt2.zero_grad(set_to_none=True)

    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-6, rtol=1e-6)


def test_scheduler_bf16_weight_decay_closure_and_convergence() -> None:
    torch.manual_seed(7)
    x = torch.randn(32, 16)
    y = torch.randn(32, 8)
    model = nn.Sequential(nn.Linear(16, 24), nn.SiLU(), nn.Linear(24, 8))
    opt = Pion(model.parameters(), lr=5e-2, weight_decay=0.01, momentum="lie_lie")
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)

    def closure() -> torch.Tensor:
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        return loss

    loss_start = float(opt.step(closure).item())
    sched.step()
    for _ in range(25):
        loss_end = float(opt.step(closure).item())
        sched.step()

    assert loss_end < loss_start
    assert opt.param_groups[0]["lr"] < 5e-2

    # bfloat16 parameter support
    p_bf16 = nn.Parameter(torch.randn(16, 12, dtype=torch.bfloat16))
    p_bf16.grad = torch.randn(16, 12, dtype=torch.bfloat16)
    opt_bf16 = Pion([p_bf16], lr=1e-2, momentum="transported_ambient_ambient")
    opt_bf16.step()
    assert p_bf16.dtype == torch.bfloat16
    assert torch.isfinite(p_bf16.float()).all()


def test_invalid_config_raises() -> None:
    p = nn.Parameter(torch.randn(4, 4))
    with pytest.raises(ValueError):
        Pion([p], momentum="unknown_mode")
    with pytest.raises(ValueError):
        Pion([p], update_side="diagonal")
    with pytest.raises(ValueError):
        Pion([p], scaling="bad")
    with pytest.raises(ValueError):
        Pion([p], degree=0)
    with pytest.raises(ValueError):
        Pion([p], lr=-1.0)
    with pytest.raises(ValueError):
        Pion([p], compress_bits=3)
    with pytest.raises(ValueError):
        Pion([p], codebook_refresh_interval=-1)


@pytest.mark.parametrize("momentum", ["lie_lie", "transported_ambient_ambient", "msign"])
@pytest.mark.parametrize("compress_state", [False, True])
def test_torch_compile_optimizer_step_parity(momentum: str, compress_state: bool) -> None:
    torch.manual_seed(16)
    m_eager = nn.Sequential(nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 8))
    m_comp = copy.deepcopy(m_eager)

    kwargs = dict(
        lr=1e-2,
        momentum=momentum,
        update_side="alternate",
        compress_state=compress_state,
        compress_bits=4 if compress_state else 8,
        stochastic_rounding=False,
        ns_use_bf16=False,
    )
    opt_eager = Pion(m_eager.parameters(), **kwargs)
    opt_comp = Pion(m_comp.parameters(), **kwargs)

    # One warmup step to initialize lazy optimizer state (period/codebook/buffers)
    x0 = torch.randn(4, 16)
    m_eager(x0).pow(2).mean().backward()
    m_comp(x0).pow(2).mean().backward()
    opt_eager.step()
    opt_comp.step()
    opt_eager.zero_grad(set_to_none=True)
    opt_comp.zero_grad(set_to_none=True)

    compiled_step = torch.compile(opt_comp.step, backend="aot_eager")
    for _ in range(4):
        x = torch.randn(4, 16)
        m_eager(x).pow(2).mean().backward()
        m_comp(x).pow(2).mean().backward()
        opt_eager.step()
        compiled_step()
        opt_eager.zero_grad(set_to_none=True)
        opt_comp.zero_grad(set_to_none=True)

    for p_e, p_c in zip(m_eager.parameters(), m_comp.parameters()):
        assert torch.allclose(p_e, p_c, atol=1e-6, rtol=1e-6)
        step_t = opt_comp.state[p_c]["step"]
        assert isinstance(step_t, torch.Tensor)
        assert step_t.ndim == 0 and step_t.dtype == torch.int64
        assert int(step_t.item()) == 5


def test_update_side_min_matches_smaller_dimension() -> None:
    torch.manual_seed(17)
    tall_w0 = torch.randn(32, 16)
    tall_g = torch.randn(32, 16)
    wide_w0 = torch.randn(16, 32)
    wide_g = torch.randn(16, 32)

    p_tall_min = nn.Parameter(tall_w0.clone())
    p_tall_in = nn.Parameter(tall_w0.clone())
    p_wide_min = nn.Parameter(wide_w0.clone())
    p_wide_out = nn.Parameter(wide_w0.clone())

    opt_min = Pion(
        [p_tall_min, p_wide_min], lr=1e-2, momentum="msign", update_side="min", ns_use_bf16=False
    )
    opt_in = Pion([p_tall_in], lr=1e-2, momentum="msign", update_side="in", ns_use_bf16=False)
    opt_out = Pion([p_wide_out], lr=1e-2, momentum="msign", update_side="out", ns_use_bf16=False)

    p_tall_min.grad = tall_g.clone()
    p_tall_in.grad = tall_g.clone()
    p_wide_min.grad = wide_g.clone()
    p_wide_out.grad = wide_g.clone()

    opt_min.step()
    opt_in.step()
    opt_out.step()

    assert torch.allclose(p_tall_min.data, p_tall_in.data, atol=1e-6, rtol=1e-6)
    assert torch.allclose(p_wide_min.data, p_wide_out.data, atol=1e-6, rtol=1e-6)


def test_matrix_exp_truncated_degree2_fused_parity() -> None:
    torch.manual_seed(18)
    w = torch.randn(24, 16)
    a_in = torch.randn(16, 16)
    a_in = 0.05 * (a_in - a_in.t())
    a_out = torch.randn(24, 24)
    a_out = 0.05 * (a_out - a_out.t())

    ref_in = w @ (a_in + 0.5 * (a_in @ a_in))
    got_in = matrix_exp_truncated(a_in, degree=2, left_mult=w)
    assert torch.allclose(got_in, ref_in, atol=1e-6, rtol=1e-6)

    ref_out = (a_out + 0.5 * (a_out @ a_out)) @ w
    got_out = matrix_exp_truncated(a_out, degree=2, right_mult=w)
    assert torch.allclose(got_out, ref_out, atol=1e-6, rtol=1e-6)


def test_polar_express_preserves_spectrum_and_skew() -> None:
    torch.manual_seed(19)
    w0 = torch.randn(20, 16)
    s0 = torch.linalg.svdvals(w0)
    g = torch.randn(20, 16)

    p = nn.Parameter(w0.clone())
    opt = PionOrthoExp([p], lr=1e-2, ns_mode="polar_express", ns_steps=3, ns_use_bf16=False)
    for _ in range(3):
        p.grad = g.clone()
        opt.step()

    s1 = torch.linalg.svdvals(p.data)
    rel_err = float((s1 - s0).norm().item() / s0.norm().item())
    assert rel_err < 1e-3

    with pytest.raises(ValueError):
        PionOrthoExp([p], ns_mode="invalid")
