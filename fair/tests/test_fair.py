from collections import Counter

import numpy as np
import pytest

from fair.design import GRIDS, panel, prepare, read_inputs
from fair.run import pinn_hardware
from fair.score import check_fork, evaluate, selected, target


def test_resume_rejects_mixed_precision(tmp_path):
    cases = list(panel(True))
    assert pinn_hardware("cpu", tmp_path, cases)["dtype"] == "torch.float64"
    case = tmp_path / cases[-1].name
    case.mkdir()
    (case / "PINN.json").write_text('{"dtype": "torch.float32"}')
    with pytest.raises(RuntimeError, match="precision"):
        pinn_hardware("cpu", tmp_path, cases)


def test_design_and_seeds():
    cases = list(panel())
    assert len(cases) == len({c.seed for c in cases}) == 168
    assert not {c.seed for c in cases} & {c.seed for c in panel(True)}
    assert Counter(c.key for c in cases) == dict(emt=48, toggle=40, repressilator=40, **{"mixed-2": 40})
    assert len(GRIDS["3h"]) == 97
    assert len(GRIDS["dense-early"]) == 273
    np.testing.assert_array_equal(np.intersect1d(GRIDS["dense-early"], GRIDS["3h"]), GRIDS["3h"])


def test_paired_inputs_and_checksums(tmp_path):
    case = next(panel(True))
    prepare(tmp_path, case)
    path = tmp_path / case.name / "input"
    m, t, x, q = read_inputs(path)
    assert x.shape == (9, 101, 2) and len(t) == 101 and q.shape == (8, 12)
    assert "truth_coordinates" not in m and "initial_conditions" not in m
    floor = np.log(.12)
    assert (q[:, 4:6] >= np.logaddexp(q[:, 0], q[:, 1])[:, None] + floor - 1e-12).all()
    assert (q[:, 6:8] >= q[:, 2:4] + floor - 1e-12).all()
    prepare(tmp_path, case)
    (path / m["times_file"]).write_text("0\n")
    with pytest.raises(ValueError, match="Checksum"):
        prepare(tmp_path, case)


def test_own_loss_selection_and_failure():
    starts = [dict(start=i, objective=i, finite=True, converged=i > 0) for i in range(8)]
    pool = [dict(score=value, q=[i]) for i, value in enumerate((None, 1, 3, 2, 4, 5, 6, 7))]
    simple = dict(attempts=starts, selected=1)
    pinn = dict(screen=pool, order=[1, 3, 2], plain=pool[1:4][::-1], restore=[dict(q=None)] * 3)
    rows = list(selected(dict(PINN=pinn, LS=simple, WENDy=simple)))
    assert rows[0][-1] == rows[1][-1] == 1
    assert rows[2][-1] == 1 and rows[4][-1] == 2
    assert rows[3][2] == rows[5][2] == "failed"


@pytest.mark.parametrize("key,sinks", [("toggle", 2), ("mixed-2", 4), ("repressilator", 0), ("emt", 7)])
def test_generator_recovery(key, sinks):
    check_fork()
    case = next(c for c in panel(True) if c.key == key)
    q, _, count, margins = target(case.key, case.point)
    assert count == sinks
    if key == "emt":
        assert len(margins) == 87
    row = evaluate(case, q)
    assert row["region"] and row["graph"] and row["sinks"]
    assert row["trajectory"] < 1e-6 and not row["issues"]


def test_structured_fit_continues_after_first_finite_cost():
    from types import SimpleNamespace
    from topological_validation.examples import mixed_2
    from topological_validation.threshold_profile import NodeProfile

    model, truth = mixed_2()
    states = np.exp(np.random.default_rng(1).normal(1., .6, (3, 21, 2)))
    tests = SimpleNamespace(V=np.eye(21), Vp=np.zeros((21, 21)))
    profile = NodeProfile(model, 1, states, np.arange(21), truth.gamma, truth.hill_exponent, tests)
    t = model.threshold_products(truth)[profile.edges]
    left, right = [profile.responses(e, threshold) for e, threshold in zip(profile.edges, t, strict=True)]
    profile.target = ((1 + 2 * left) * (1 + 3 * right)).ravel()
    first, _ = profile.structured_fit(t, sweeps=1)
    final, _ = profile.structured_fit(t)
    assert first > 1e-3
    assert final < 1e-8 * first


def test_frozen_plan_and_resume(tmp_path):
    import json
    from dataclasses import asdict
    from fair.run import PROTOCOL, freeze

    cases = list(panel())
    archive = json.loads(PROTOCOL.with_suffix(".json").read_text())
    assert [asdict(case) for case in cases] == archive["cases"]
    assert len({case.name for case in cases}) == len(cases)
    folder = freeze(tmp_path, cases, False)
    assert folder == freeze(tmp_path, cases, False)
    with pytest.raises(RuntimeError, match="case design"):
        freeze(tmp_path, cases[:-1], False)
    (folder / "protocol.json").write_text("{}")
    with pytest.raises(RuntimeError, match="Frozen files"):
        freeze(tmp_path, cases, False)
