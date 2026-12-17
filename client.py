"""Standalone blind competition client for Challenge 2.4 (Titan 300 Column Reverse Engineering).

Strictly blind: NEVER imports ColumnOracle, truth(), or score(). Supports L1 (delegating to
sealed titan_l1), L2, and L3 (TitanModelV2 + optional zero-leakage prior-trained TitanMLRuntime).
Matches the official organiser ColumnClient HTTP protocol, full-acquisition billing, and
posterior-consistent identifiability rules.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import l1_solver  # noqa: E402
import oracle_compat as oc  # noqa: E402
import physics as ph  # noqa: E402
from ml_module import TitanMLRuntime  # noqa: E402

PRIOR = oc.PRIOR
prior_sigma = oc.prior_sigma
nominal_value = oc.nominal_value
DEFAULT_BUDGET = 3000.0
DEFAULT_TIME_LIMIT_S = 5400.0


def classify_identifiability(sigma: float, sp: float) -> str:
    """Official posterior identifiability rule: sigma / prior_sigma (<0.10 well, <0.50 coarse, else not)."""
    ratio = float(sigma) / float(sp)
    if ratio < 0.1:
        return "well"
    if ratio < 0.5:
        return "coarse"
    return "not"


def parse_server_url(url: str) -> tuple[str, int]:
    """Parse an HTTP server URL (or host:port) into (host, port) for ColumnClient(host, port)."""
    raw = str(url).strip()
    if not raw:
        raise ValueError("Server URL must not be empty")
    normalized = raw if "://" in raw else f"http://{raw}"
    parsed = urlparse(normalized)
    host = parsed.hostname
    if not host:
        raise ValueError(f"Could not parse hostname from URL: {url!r}")
    port = parsed.port
    if port is None:
        port = 443 if parsed.scheme == "https" else 8790
    if not (1 <= int(port) <= 65535):
        raise ValueError(f"Invalid port {port!r} in URL: {url!r}")
    return str(host), int(port)


def connect_column_client(url: str, timeout: float = 120.0):
    """Instantiate ColumnClient(host, port, timeout) from an organiser --url string."""
    ColumnClient = oc.import_column_client()
    host, port = parse_server_url(url)
    return ColumnClient(host, port, timeout=timeout)


class BudgetedColumn:
    """Public-API column wrapper tracking official full-acquisition cost and wall-clock time."""

    def __init__(
        self,
        col,
        budget: float | None = DEFAULT_BUDGET,
        time_limit_s: float | None = DEFAULT_TIME_LIMIT_S,
    ):
        self.col = col
        self.budget = None if budget is None else float(budget)
        self.time_limit_s = None if time_limit_s is None else float(time_limit_s)
        self.used = 0.0
        self.images = 0
        self.server_budget_used: float | None = None
        self.t0 = time.monotonic()

    def left(self) -> float:
        if self.budget is None:
            return float("inf")
        return self.budget - self.used

    def time_left(self) -> float:
        if self.time_limit_s is None:
            return float("inf")
        return self.time_limit_s - (time.monotonic() - self.t0)

    def acquire(self, exposure_s: float = 0.01, binning: int = 8) -> dict:
        c = ph.acquisition_cost(exposure_s, binning)
        if self.budget is not None and self.used + c > self.budget + 1e-9:
            raise RuntimeError(
                f"Acquisition budget exceeded: {self.used:.3f} of {self.budget:.1f} used, next costs {c:.3f}"
            )
        shot = self.col.acquire(exposure_s=exposure_s, binning=binning)
        billed = float(shot["cost"]) if "cost" in shot else c
        self.used += billed
        self.images += 1
        if "budget_used" in shot:
            self.server_budget_used = float(shot["budget_used"])
        return shot

    def billing_summary(self) -> dict:
        """Read authoritative server billing when present; fall back to exact client formula."""
        st = self.col.state()
        info = self.col.info() if hasattr(self.col, "info") else {}
        images = int(st.get("acquisitions", info.get("acquisitions", self.images)))
        if "budget_used" in st:
            budget_used = float(st["budget_used"])
            source = "server"
        elif "budget_used" in info:
            budget_used = float(info["budget_used"])
            source = "server"
        elif self.server_budget_used is not None:
            budget_used = float(self.server_budget_used)
            source = "server"
        else:
            budget_used = float(self.used)
            source = "client_formula"
        budget_limit = info.get("budget")
        if budget_limit is None:
            budget_limit = self.budget
        return {
            "images": images,
            "budget_used": round(budget_used, 6),
            "budget_source": source,
            "budget_limit": None if budget_limit is None else float(budget_limit),
        }

    def __getattr__(self, name: str):
        return getattr(self.col, name)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _normalize_identifiability(sub: dict, nominal: dict) -> None:
    """Align every identifiability verdict strictly with submitted sigma / prior_sigma."""
    ids = {}
    for el, params in sub["estimates"].items():
        nom_el = nominal.get(el, {})
        for k, pair in params.items():
            sp = prior_sigma(k, nom_el)
            ids[f"{el}.{k}"] = classify_identifiability(float(pair[1]), sp)
    sub["identifiability"] = ids


def build_fallback_submission(
    col,
    *,
    team: str,
    level: str,
    seed: int,
    elapsed_s: float = 0.0,
) -> dict:
    """Build official nominal+prior fallback JSON before acquisitions start."""
    hidden = col.hidden_parameters()
    nom = col.nominal()
    estimates: dict[str, dict[str, list[float]]] = {}
    ident: dict[str, str] = {}
    for el, params in hidden.items():
        nom_el = nom.get(el, {})
        for k in params:
            v = nominal_value(k, nom_el)
            s = prior_sigma(k, nom_el)
            estimates.setdefault(el, {})[k] = [float(v), float(s)]
            ident[f"{el}.{k}"] = classify_identifiability(s, s)
    return {
        "team": team,
        "level": level,
        "seed": int(seed),
        "acquisitions": 0.0,
        "images": 0,
        "seconds": round(float(elapsed_s), 1),
        "estimates": estimates,
        "identifiability": ident,
    }


def _replay_billing(level: str, rec: dict, default_binning: int) -> tuple[int, float, str]:
    images = int(rec.get("images", rec.get("acquisitions", 0)))
    if "budget_used" in rec:
        return images, float(rec["budget_used"]), str(rec.get("budget_source", "replay"))
    if level == "L1":
        return images, float(images) * ph.acquisition_cost(0.00015, 2), "client_formula"
    rows = rec.get("rows", [])
    binning = int(rec.get("binning", default_binning))
    total = 0.0
    billed_images = 0
    for r in rows:
        if str(r.get("rejected", "")).startswith("acquire_error:") and float(r.get("cost", 0.0)) == 0.0:
            continue
        reps_r = 1 if r.get("kind") == "current" else max(1, int(r.get("reps_acquired", r.get("reps", 1))))
        if "cost" in r and float(r["cost"]) > 0.0:
            total += float(r["cost"])
        else:
            exp_s, use_bin = ph.choose_exposure_and_binning(r, binning=binning)
            total += reps_r * ph.acquisition_cost(exp_s, use_bin)
        billed_images += reps_r
    if images > 0 and billed_images != images:
        # Preserve exact count when an archived record omitted cost on a failed/extra row
        total = total * (images / max(billed_images, 1))
    return images, total, "client_formula"


def _validate_submission(
    sub: dict,
    level: str,
    seed: int,
    acquisitions: float | int,
    budget: float | int | None,
    *,
    nominal: dict | None = None,
    hidden: dict | None = None,
) -> None:
    """Strict blind schema, finite-number, budget, coverage, and identifiability-consistency check."""
    required = {"team", "level", "seed", "acquisitions", "estimates", "identifiability"}
    missing = required - set(sub)
    if missing:
        raise ValueError(f"Submission missing keys: {sorted(missing)}")
    if sub["level"] != level or int(sub["seed"]) != int(seed):
        raise ValueError("Submission level/seed mismatch")
    acq = float(sub["acquisitions"])
    if not (math.isfinite(acq) and acq >= 0.0):
        raise ValueError(f"Invalid acquisitions value: {sub['acquisitions']!r}")
    if budget is not None and acq > float(budget) + 1e-6:
        raise ValueError(f"Acquisitions {acq} exceed budget {budget}")
    if "images" in sub:
        imgs = int(sub["images"])
        if imgs < 0:
            raise ValueError(f"Invalid images count: {sub['images']!r}")
    if hidden is not None:
        expected_keys = {f"{el}.{k}" for el, ks in hidden.items() for k in ks}
        actual_est_keys = {f"{el}.{k}" for el, ps in sub["estimates"].items() for k in ps}
        if actual_est_keys != expected_keys:
            raise ValueError(
                f"Estimate parameter mismatch: missing={sorted(expected_keys - actual_est_keys)}, "
                f"extra={sorted(actual_est_keys - expected_keys)}"
            )
        if set(sub["identifiability"]) != expected_keys:
            raise ValueError("Identifiability parameter set does not match hidden_parameters()")
    for el, params in sub["estimates"].items():
        for k, pair in params.items():
            if not (isinstance(pair, list) and len(pair) == 2):
                raise ValueError(f"Invalid estimate format for {el}.{k}")
            val, sig = float(pair[0]), float(pair[1])
            if not (math.isfinite(val) and math.isfinite(sig) and sig > 0.0 and abs(val) < 1e12 and sig < 1e12):
                raise ValueError(f"Non-finite or non-positive estimate for {el}.{k}: {pair}")
            if nominal is not None:
                sp = prior_sigma(k, nominal.get(el, {}))
                expected_cls = classify_identifiability(sig, sp)
                actual_cls = sub["identifiability"].get(f"{el}.{k}")
                if actual_cls != expected_cls:
                    raise ValueError(
                        f"Identifiability mismatch for {el}.{k}: claimed={actual_cls!r}, "
                        f"expected={expected_cls!r} from sigma/prior={sig / sp:.6f}"
                    )
    for p, cls in sub["identifiability"].items():
        if cls not in ("well", "coarse", "not"):
            raise ValueError(f"Invalid identifiability class for {p}: {cls}")


def _handle_non_converged(
    sub_raw: dict,
    diag: dict,
    nom_public: dict | None,
    level: str,
    seed: int,
    *,
    max_xy_rms: float = 10.0,
    inflate_factor: float = 1.5,
) -> None:
    """Gracefully degrade a finite, low-residual non-converged fit instead of crashing to nominal."""
    x_hat = diag.get("x_hat")
    xy_rms = float(diag.get("xy_rms", diag.get("weighted_rms", float("inf"))))
    x_ok = isinstance(x_hat, list) and len(x_hat) > 0 and all(math.isfinite(float(v)) for v in x_hat)
    est_ok = True
    for el, params in sub_raw.get("estimates", {}).items():
        for k, pair in params.items():
            if not (isinstance(pair, list) and len(pair) == 2):
                est_ok = False
                break
            v, s = float(pair[0]), float(pair[1])
            if not (math.isfinite(v) and math.isfinite(s) and s > 0.0 and abs(v) < 1e12 and s < 1e12):
                est_ok = False
                break
    if not (x_ok and est_ok and math.isfinite(xy_rms) and xy_rms < max_xy_rms):
        raise RuntimeError(
            f"Solver diverged for {level} seed={seed} (xy_rms={xy_rms}, x_ok={x_ok}, est_ok={est_ok})"
        )
    for el, params in sub_raw["estimates"].items():
        for k, pair in params.items():
            v, s = float(pair[0]), float(pair[1])
            s_new = s * inflate_factor
            if nom_public is not None:
                sp = prior_sigma(k, nom_public.get(el, {}))
                s_new = min(sp, s_new)
            params[k] = [v, float(s_new)]
    diag["degraded_non_converged"] = True
    diag["degraded_sigma_factor"] = float(inflate_factor)
    print(
        f"[WARN] {level} seed={seed}: optimizer hit iteration/tolerance limit with finite xy_rms={xy_rms:.3f}; "
        f"inflating sigma by {inflate_factor:.2f}x instead of reverting to nominal fallback.",
        file=sys.stderr,
        flush=True,
    )


def solve_blind_column(
    col,
    out_dir: Path | None = None,
    *,
    out_file: Path | None = None,
    team: str = "Solo",
    use_ml: bool = True,
    ml_mode: str = "auto",
    binning: int = 2,
    replay_measurements: Path | None = None,
    budget_limit: float | None = DEFAULT_BUDGET,
    time_limit_s: float | None = DEFAULT_TIME_LIMIT_S,
    expected_level: str | None = None,
    expected_seed: int | None = None,
) -> dict:
    """Acquire (or replay) blind measurements and produce a validated submission JSON."""
    ph.ensure_setup()
    t0 = time.monotonic()

    if out_dir is None and out_file is None:
        raise ValueError("Provide out_dir and/or out_file")

    tmp_ctx = tempfile.TemporaryDirectory(prefix="titan_next_work_") if out_dir is None else None
    work_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        state = col.state()
        level = state["level"]
        seed = int(state["seed"])
        if expected_level is not None and level != expected_level:
            raise ValueError(f"Server level {level!r} does not match requested --level {expected_level!r}")
        if expected_seed is not None and seed != int(expected_seed):
            raise ValueError(f"Server seed {seed} does not match requested --seed {expected_seed}")

        info = col.info() if hasattr(col, "info") else {}
        eff_budget = info.get("budget")
        if eff_budget is None:
            eff_budget = budget_limit
        eff_time_limit = info.get("time_limit_s")
        if eff_time_limit is None:
            eff_time_limit = time_limit_s

        bcol = (
            col
            if isinstance(col, BudgetedColumn)
            else BudgetedColumn(col, budget=eff_budget, time_limit_s=eff_time_limit)
        )

        # Write nominal+prior fallback JSON first (exact organiser safety pattern against timeouts)
        if out_file is not None and hasattr(col, "hidden_parameters") and hasattr(col, "nominal"):
            fb = build_fallback_submission(col, team=team, level=level, seed=seed, elapsed_s=time.monotonic() - t0)
            _write_json_atomic(out_file, fb)

        nom_public = col.nominal() if hasattr(col, "nominal") else None
        hidden_params = col.hidden_parameters() if hasattr(col, "hidden_parameters") else None

        if level == "L1":
            rec = (
                json.loads(replay_measurements.read_text())
                if replay_measurements is not None
                else l1_solver.acquire(bcol, compact=False)
            )
            sub_raw, diag = l1_solver.solve(rec, work_dir, team=team)
            if nom_public is None:
                nom_public = l1_solver.Projection().m.public_nominal
            if not diag.get("converged", True):
                _handle_non_converged(sub_raw, diag, nom_public, level, seed)
        elif level in ("L2", "L3"):
            if replay_measurements is not None:
                rec = json.loads(replay_measurements.read_text())
            else:
                rec = ph.collect_v2(bcol, work_dir, binning=binning, overwrite=True)

            m = ph.TitanModelV2(level)
            if nom_public is None:
                nom_public = m.m.public_nominal
            ml_kw = {}
            if use_ml and ml_mode != "none":
                ml = TitanMLRuntime.load(level)
                eff_mode = "full" if ml_mode == "auto" else ml_mode
                if eff_mode == "full":
                    ml_kw = dict(
                        bias_fn=ml.bias_fn,
                        warm_start_fn=ml.warm_start,
                        sigma_calibrator=ml.calibrate_sigma_post_bias,
                    )
                elif eff_mode == "bias_cal":
                    ml_kw = dict(
                        bias_fn=ml.bias_fn,
                        warm_start_fn=None,
                        sigma_calibrator=ml.calibrate_sigma_post_bias,
                    )
                elif eff_mode == "bias_only":
                    ml_kw = dict(bias_fn=ml.bias_fn, warm_start_fn=None, sigma_calibrator=None)
                elif eff_mode == "cal_only":
                    ml_kw = dict(bias_fn=None, warm_start_fn=None, sigma_calibrator=ml.calibrate_sigma)
                else:
                    raise ValueError(f"Unsupported ml_mode: {ml_mode}")
            sub_raw, diag = m.fit_v2(rec["rows"], use_au=True, use_radius=True, **ml_kw)
            if not diag["converged"]:
                _handle_non_converged(sub_raw, diag, nom_public, level, seed)
        else:
            raise ValueError(f"Unsupported level: {level}")

        if replay_measurements is not None:
            images, budget_used, budget_source = _replay_billing(level, rec, binning)
        else:
            billing = bcol.billing_summary()
            images = billing["images"]
            budget_used = billing["budget_used"]
            budget_source = billing["budget_source"]

        elapsed_s = time.monotonic() - t0
        sub = {
            "team": team,
            "level": level,
            "seed": seed,
            "acquisitions": round(float(budget_used), 3),
            "images": int(images),
            "seconds": round(float(elapsed_s), 1),
            "estimates": sub_raw["estimates"],
            "identifiability": dict(sub_raw["identifiability"]),
        }
        _normalize_identifiability(sub, nom_public)
        _validate_submission(
            sub,
            level,
            seed,
            sub["acquisitions"],
            eff_budget,
            nominal=nom_public,
            hidden=hidden_params,
        )

        diag["billing"] = {
            "images": int(images),
            "budget_used": round(float(budget_used), 6),
            "budget_source": budget_source,
            "budget_limit": None if eff_budget is None else float(eff_budget),
        }
        (work_dir / "fit.json").write_text(json.dumps(diag, indent=2, allow_nan=False))
        if out_dir is not None:
            _write_json_atomic(Path(out_dir) / "submission.json", sub)
        if out_file is not None:
            _write_json_atomic(Path(out_file), sub)
        return sub
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Blind Titan 300 ColumnClient solver (L1/L2/L3).")
    ap.add_argument("--url", "--server", dest="url", default="http://127.0.0.1:8790", help="Column-oracle server URL")
    ap.add_argument("--level", choices=["L1", "L2", "L3"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True, help="Output submission JSON file (or directory)")
    ap.add_argument("--work-dir", type=Path, default=None, help="Optional directory for measurements.json & fit.json")
    ap.add_argument("--team", default="Solo")
    ap.add_argument("--budget", type=float, default=DEFAULT_BUDGET)
    ap.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT_S)
    ap.add_argument("--no-ml", action="store_true")
    ap.add_argument("--ml-mode", choices=["auto", "full", "bias_cal", "bias_only", "cal_only", "none"], default="auto")
    ap.add_argument("--binning", type=int, default=2)
    args = ap.parse_args(argv)

    client = connect_column_client(args.url)
    out_is_file = args.out.suffix.lower() == ".json"
    out_file = args.out if out_is_file else None
    out_dir = args.work_dir if out_is_file else args.out
    sub = solve_blind_column(
        client,
        out_dir=out_dir,
        out_file=out_file,
        team=args.team,
        use_ml=not args.no_ml,
        ml_mode=args.ml_mode,
        binning=args.binning,
        budget_limit=args.budget,
        time_limit_s=args.time_limit,
        expected_level=args.level,
        expected_seed=args.seed,
    )
    target = str(out_file if out_file is not None else Path(args.out) / "submission.json")
    print(
        json.dumps(
            {
                "status": "ok",
                "level": sub["level"],
                "seed": sub["seed"],
                "acquisitions": sub["acquisitions"],
                "images": sub["images"],
                "seconds": sub["seconds"],
                "out": target,
            }
        )
    )


if __name__ == "__main__":
    main()
