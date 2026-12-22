import numpy as np
import pytest
import torch

from topological_validation.examples import BUILDERS
from topological_validation.inference import integral
from topological_validation.inference.devices import device_dtype, resolve_device
from topological_validation.inference.integral import HillField, IntegralNet, Stage
from topological_validation.parameterization import LUTParameterization


@pytest.mark.parametrize("cuda,mps,expected", [
    (True, True, "cuda"), (True, False, "cuda"), (False, True, "mps"), (False, False, "cpu"),
])
def test_local_device_order(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert resolve_device().type == expected
    assert resolve_device("cpu").type == "cpu"
    assert device_dtype(resolve_device()) == (torch.float32 if expected == "mps" else torch.float64)
    if mps:
        assert resolve_device("mps").type == "mps"
        with pytest.raises(ValueError, match="float32"):
            resolve_device("mps", dtype="float64")
    else:
        with pytest.raises(ValueError, match="MPS"):
            resolve_device("mps")
    if not cuda:
        assert resolve_device(dtype="float64").type == "cpu"
        with pytest.raises(ValueError, match="CUDA"):
            resolve_device("cuda")


def test_single_precision_field_with_double_precision_solves(monkeypatch):
    # Check the Mac precision path without requiring a Metal device in CI.
    model, p = BUILDERS["emt"]()
    t = np.r_[np.arange(0., 48.25, .25), np.arange(51, 289, 3)]
    x = np.exp(.1 * np.random.default_rng(13).normal(size=(2, len(t), 6)))
    q = LUTParameterization(model, p).encode(p)

    def run_steps():
        field = HillField(model, p.gamma, p.hill_exponent, device="cpu")
        net = IntegralNet(field, t, x, Stage(7, True, 2, 1.45, ((1., 2),)), restore=True)
        return integral.optimize(net, field.gamma.new_tensor(q)[None], chunk=1)

    reference = run_steps()
    monkeypatch.setattr(integral, "device_dtype", lambda device: torch.float32)
    for actual, expected in zip(run_steps(), reference, strict=True):
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual.double(), expected, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("key", ["toggle", "mixed-2", "repressilator", "emt", "mixed-3"])
def test_field_and_quotient(key):
    model, p = BUILDERS[key]()
    field = HillField(model, p.gamma, p.hill_exponent, device="cpu")
    q = torch.tensor(LUTParameterization(model, p).encode(p))
    u = field.encode(q)
    torch.testing.assert_close(field.encode(field.decode(u)), u)
    # Choose states at Hill thresholds to exercise the steep parts of the field.
    x = np.ones(model.node_count)
    for edge, theta in zip(model.edges, p.theta, strict=True):
        x[edge.source] = theta
    z = torch.tensor(np.log(x))
    f, jz, ju = field(z[None, None, None], u[None], True)
    np.testing.assert_allclose(f.flatten(), model.rhs(0, x, p, "hill") / x, atol=1e-12)
    az, au = torch.autograd.functional.jacobian(
        lambda a, b: field(a[None, None, None], b[None]).flatten(), (z, u)
    )
    torch.testing.assert_close(jz[0, 0, 0], az)
    torch.testing.assert_close(ju[0, 0, 0], au)


@pytest.mark.parametrize("adaptive", [True, False])
def test_irregular_integral_and_terminal_derivatives(adaptive):
    model, p = BUILDERS["emt"]()
    field = HillField(model, p.gamma, p.hill_exponent, device="cpu")
    rng = np.random.default_rng(13)
    t = np.r_[np.arange(0, 48.25, .25), np.arange(51, 289, 3)]
    x = np.exp(.1 * rng.normal(size=(2, len(t), 6)))
    x[1, -40:, 0] *= np.exp(np.linspace(-2, 2, 40))
    stage = Stage(7, adaptive, 2, 1.45, ((1., 2),))
    net = IntegralNet(field, t, x, stage, restore=True)
    assert net.gate.tolist() == [True, False]
    np.testing.assert_allclose(net.h.flatten(), np.repeat(t[1:] - t[:-1], 2) / 2)
    w = net.initial(2)
    u = field.encode(torch.tensor(LUTParameterization(model, p).encode(p)))[None].repeat(2, 1)
    dw, du = (torch.tensor(rng.normal(size=v.shape)) for v in (w, u))
    r, jw, ju = net.residual(w, u, 3., jac=True)
    expected, dr = torch.autograd.functional.jvp(lambda a, b: net.residual(a, b, 3.), (w, u), (dw, du))
    torch.testing.assert_close(r, expected)
    applied = jw @ dw.unsqueeze(-1) + ju @ du[:, None, :, None]
    torch.testing.assert_close(applied.squeeze(-1), dr, rtol=1e-10, atol=1e-10)
    assert torch.count_nonzero(r[:, 1, -78:]) == 0
    assert torch.count_nonzero(r[:, 0, -78:]) > 0


def test_streamed_steps_match_batched_steps():
    from topological_validation.inference.integral import optimize
    model, p = BUILDERS["mixed-2"]()
    field = HillField(model, p.gamma, p.hill_exponent, device="cpu")
    t = np.linspace(0., 20., 41)
    x = np.exp(np.random.default_rng(12).normal(0., .1, (3, 41, 2)))
    q = torch.tensor(LUTParameterization(model, p).encode(p))
    starts = torch.stack((q, q + .2))
    net = IntegralNet(field, t, x, Stage(6, True, 2, 1.45, ((1., 2), (2., 1))), restore=True)
    reference = optimize(net, starts, chunk=3)
    for streamed, full in zip(optimize(net, starts, chunk=1), reference, strict=True):
        torch.testing.assert_close(streamed, full, rtol=1e-8, atol=1e-9)
    for i, q0 in enumerate(starts):
        for one, full in zip(optimize(net, q0[None]), reference, strict=True):
            torch.testing.assert_close(one[0], full[i], rtol=1e-8, atol=1e-9)


def test_no_gate_and_invalid_measurements():
    from topological_validation.inference.integral import fit_integral
    model, p = BUILDERS["toggle"]()
    field = HillField(model, p.gamma, p.hill_exponent, device="cpu")
    t = np.linspace(0., 20., 51)
    x = np.exp(.1 * np.column_stack((t, -t)))[None]
    q = LUTParameterization(model, p).encode(p)
    stage = Stage(6, False, 1, 1.3, ((.1, 2),))
    result = fit_integral(field, t, x, np.stack((q, q + .05)), refinements=1, batch=2,
                          screen=stage, refine=stage)
    assert result["order"] and result["gate"] == [False]
    assert result["plain"] == result["restore"]
    assert result["plain"][0]["score"] == pytest.approx(sum(result["plain"][0]["components"]))
    with pytest.raises(ValueError, match="strictly increasing"):
        IntegralNet(field, t[::-1].copy(), x, stage)
    with pytest.raises(ValueError, match="positive"):
        IntegralNet(field, t, x * 0., stage)
    with pytest.raises(ValueError, match="40 observations"):
        IntegralNet(field, t[:20], x[:, :20], stage, restore=True)
