import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import titan_extended as ext
import titan_reliable as rel


def test_plan():
    old = ext.design("L2", True)
    new = rel.plan("L2")
    assert len(new) == len(old) == 75
    assert rel.plan("L3") == ext.design("L3")
    assert new == old
    with pytest.raises(ValueError):
        rel.plan("L1")


@pytest.mark.parametrize("codes", [(1, 2), (0, 0, 2), (1, 0, 0), (1, -1)])
def test_bounded_retry(codes):
    calls = []

    def solver(fun, x0, **kw):
        i = len(calls)
        calls.append(kw)
        np.testing.assert_equal(x0, [float(i)])
        return OptimizeResult(
            x=x0 + 1,
            status=codes[i],
            success=codes[i] > 0,
            nfev=kw["max_nfev"],
            cost=4.0 - i,
            optimality=0.01,
            message="test",
        )

    r, stages = rel.optimize(
        lambda x: x, lambda x: np.eye(1), np.array([3.0]), solver=solver
    )
    assert [s["status"] for s in stages] == list(codes)
    assert r.success == (codes[-1] > 0)
    assert [s["max_nfev"] for s in stages] == [40, 40, 120][: len(codes)]
    for kw in calls[1:]:
        assert kw["loss"] == "soft_l1" and kw["f_scale"] == 2.0
        assert kw["ftol"] == kw["xtol"] == 1e-5


def test_current_initialization_avoids_false_peak():
    # The last high-current observation is ambiguous across the focal point.
    measured = np.array([0.8, -0.8, 4.0])

    def predict(x):
        return np.array([x[0], -x[0], 4.0 - np.log(abs(x[0] - 0.6) / 0.2)])

    start, details = rel.current_start(predict, measured, np.array([2.5]), [0])
    assert abs(start[0] - 0.8) < 0.01
    assert details["selected"] != "nominal"
    x, d = rel.current_start(predict, predict(np.zeros(1)), np.array([2.5]), [0])
    assert d["selected"] == "nominal"
    assert x[0] == 0.0


def test_calibration_keeps_raw_measurements_and_rejects_wrong_reference():
    rows = [r | {"xy_um": [3.0, 4.0], "sigma_um": [0.2, 0.2]} for r in rel.plan("L2")]
    ref = {
        str(i): {"settings": r, "offset": [0.5, -1.0], "xy_um": [2.0, 1.0]}
        for i, r in enumerate(rel.plan("L2"))
        if ext.C3 in r["settings"]
    }
    fixed = rel.correct_c3(rows, ref)
    assert len(fixed) == len(rows)
    for a, b in zip(rows, fixed):
        assert a["xy_um"] == [3.0, 4.0]
        if ext.C3 in a["settings"]:
            assert b["xy_um"] == [2.5, 5.0]
            assert min(b["sigma_um"]) > 0.2
        else:
            assert a == b
    ref["64"]["settings"]["drive"] = 7.0
    with pytest.raises(ValueError):
        rel.correct_c3(rows, ref)


def test_discrepancy_only_widens_affected_observations():
    rows = [r | {"xy_um": [3.0, 4.0], "sigma_um": [0.2, 0.2]} for r in rel.plan("L2")]
    ref = {
        str(i): {"settings": r, "offset": [0.5, 0.0]}
        for i, r in enumerate(rel.plan("L2"))
        if ext.C3 not in r["settings"]
    }
    fixed = rel.model_noise(rows, ref)
    assert fixed[0]["xy_um"] == rows[0]["xy_um"]
    assert fixed[0]["sigma_um"] == pytest.approx([np.hypot(0.2, 0.5), 0.2])
    assert fixed[64] == rows[64]
    assert rows[0]["sigma_um"] == [0.2, 0.2]


def test_no_prediction_on_failed_fit_or_invalid_schedule(tmp_path, monkeypatch):
    class Failed:
        def __init__(self, level):
            assert level == "L3"

        def fit_candidate(self, rows):
            return {}, {"converged": False}

    monkeypatch.setattr(rel, "Model", Failed)
    rec = {"level": "L3", "seed": 244, "rows": rel.plan("L3"), "acquisitions": 96}
    out = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="converged"):
        rel.solve(rec, out, {})
    assert (out / "fit.json").exists()
    assert not (out / "submission.json").exists()
    with pytest.raises(FileExistsError):
        rel.solve(rec, out, {})
    rec["rows"][1]["drive"] += 0.5
    with pytest.raises(ValueError, match="schedule"):
        rel.solve(rec, tmp_path / "mismatch", {})
    assert not (tmp_path / "mismatch").exists()


def test_collect_checks_budget_and_state(tmp_path, monkeypatch):
    class Practice:
        count = 0
        limit = 95
        reset_count = 0

        def state(self):
            return {"level": "L3", "seed": 244, "acquisitions": self.count}

        def info(self):
            return self.state() | {"budget": self.limit}

        def reset(self):
            self.reset_count += 1

    public = Practice()
    out = tmp_path / "trial"
    with pytest.raises(ValueError, match="budget"):
        rel.collect(public, out)
    assert not out.exists()
    public.limit = 96
    monkeypatch.setattr(ext, "observe", lambda col, row, level: row)
    with pytest.raises(ValueError, match="state"):
        rel.collect(public, out)
    assert public.reset_count == 1
    assert not (out / "measurements.json").exists()


def test_invalid_estimates_are_never_saved(tmp_path, monkeypatch):
    class Invalid:
        def __init__(self, level):
            assert level == "L3"

        def fit_candidate(self, rows):
            return {"estimates": {}, "identifiability": {}}, {"converged": True}

    monkeypatch.setattr(rel, "Model", Invalid)
    rec = {"level": "L3", "seed": 244, "rows": rel.plan("L3"), "acquisitions": 96}
    with pytest.raises(ValueError, match="parameter list"):
        rel.solve(rec, tmp_path / "bad", {})
    assert not (tmp_path / "bad/submission.json").exists()


def test_legacy_adapter_requires_exact_plan_and_preserves_source():
    from legacy import for_baseline

    rec = {"level": "L2", "seed": 244, "rows": rel.plan("L2"), "acquisitions": 75}
    fixed = for_baseline(rec)
    assert fixed["isolate"] is True and "isolate" not in rec
    assert fixed["rows"] is rec["rows"]
    with pytest.raises(ValueError):
        for_baseline(rec | {"isolate": False})
    with pytest.raises(ValueError):
        for_baseline(rec | {"rows": ext.design("L2", False)})
    with pytest.raises(ValueError):
        for_baseline(rec | {"acquisitions": 74})
