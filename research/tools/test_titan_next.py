"""Unit & governance tests for tools/titan_next.

Verifies:
  1. Strict seed disjointness (12 L2 + 12 L3 dev seeds disjoint from all 139 seen seeds
     and all 14 reserved final holdout seeds).
  2. Hard runtime guard blocking accidental access to reserved holdout seeds.
  3. Zero-leakage static AST audit on physics.py, ml_module.py, and client.py
     (client.py never mentions ColumnOracle or truth; ml_module.py never uses ColumnOracle
     during training).
  4. Public-image DIRECT_8192 detector precision (0 false positives on tight 14M-electron
     POLY discs, 100% detection on wide DIRECT_8192 frames).
  5. Blind 5-spot Au {200} Bragg square extractor on NominalModel('L2') & NominalModel('L3').
  6. Exact schedule counts (well under 3000-frame budget) and submission schema validation.
"""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools" / "titan_next", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import client as cl  # noqa: E402
import physics as ph  # noqa: E402
import protocol as pr  # noqa: E402


class TestTitanNextGovernanceAndPhysics(unittest.TestCase):
    def test_protocol_disjointness_and_holdout_guard(self):
        proto = pr.load_protocol()
        dev_l2 = set(proto["dev_L2"])
        dev_l3 = set(proto["dev_L3"])
        forbidden = pr.forbidden_seed_set()
        self.assertEqual(len(dev_l2), 12)
        self.assertEqual(len(dev_l3), 12)
        self.assertTrue(dev_l2.isdisjoint(dev_l3))
        self.assertTrue(dev_l2.isdisjoint(forbidden))
        self.assertTrue(dev_l3.isdisjoint(forbidden))
        self.assertTrue(dev_l2.isdisjoint(pr.RESERVED_HOLDOUT_ALL))
        self.assertTrue(dev_l3.isdisjoint(pr.RESERVED_HOLDOUT_ALL))
        for s in pr.RESERVED_HOLDOUT_L2:
            with self.assertRaises(RuntimeError):
                pr.assert_not_reserved_holdout("L2", s)
        for s in pr.RESERVED_HOLDOUT_L3:
            with self.assertRaises(RuntimeError):
                pr.assert_not_reserved_holdout("L3", s)

    def test_blind_client_zero_oracle_or_truth_references(self):
        src = (ROOT / "tools" / "titan_next" / "client.py").read_text()
        tree = ast.parse(src)
        names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        } | {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }
        self.assertNotIn("ColumnOracle", names)
        self.assertNotIn("truth", names)
        self.assertNotIn("score", names)

    def test_ml_training_zero_oracle_references(self):
        src = (ROOT / "tools" / "titan_next" / "ml_module.py").read_text()
        tree = ast.parse(src)
        code_names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        } | {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "column_oracle" in node.module:
                imported = {alias.name for alias in node.names}
                self.assertNotIn("ColumnOracle", imported)
        self.assertNotIn("ColumnOracle", code_names)

    def test_design_budgets_and_structure(self):
        for lvl, expected_min, expected_max, img_max in [("L2", 120, 150, 260), ("L3", 250, 300, 480)]:
            sched = ph.design_v2(lvl)
            n_imgs = sum(int(r.get("reps", 1)) for r in sched)
            self.assertGreaterEqual(len(sched), expected_min)
            self.assertLessEqual(len(sched), expected_max)
            self.assertLessEqual(n_imgs, img_max)
            self.assertLess(n_imgs, 3000)
            au_cnt = sum(1 for r in sched if r["kind"] == "au")
            self.assertGreaterEqual(au_cnt, 25)
            for r in sched:
                if r["kind"] == "au":
                    self.assertTrue(r["specimen"])
                    self.assertEqual(r["drive"], 0.0)
                    self.assertEqual(r["settings"].get(ph.C1), 0.0)
                    self.assertEqual(r["settings"].get(ph.C2), 0.0)

    def test_direct_8192_detector_on_synthetic_images(self):
        rng = np.random.default_rng(42)
        # 1) Tight 14M-electron POLY disc (~50 pixels) -> MUST be False!
        img_tight = np.zeros((256, 256), dtype=int)
        img_tight[124:132, 124:132] = 220000
        is_dir, _ = ph.detect_direct_fallback(img_tight, radius_um=110.0)
        self.assertFalse(is_dir)

        # 2) Wide POLY spot with smooth 1-count Poisson halo -> MUST be False!
        img_poly = np.zeros((256, 256), dtype=int)
        yy, xx = np.mgrid[:256, :256]
        rr = np.hypot(xx - 128, yy - 128)
        lam = 400.0 * np.exp(-0.5 * (rr / 18.0) ** 2)
        img_poly = rng.poisson(lam)
        is_dir, _ = ph.detect_direct_fallback(img_poly, radius_um=500.0)
        self.assertFalse(is_dir)

        # 3) Wide DIRECT_8192 spot (8192 rays scaled by w = 120) -> MUST be True!
        img_dir = np.zeros((256, 256), dtype=int)
        pts = np.round(rng.normal(128.0, 22.0, (8192, 2))).astype(int)
        pts = np.clip(pts, 0, 255)
        np.add.at(img_dir, (pts[:, 0], pts[:, 1]), 1)
        img_dir = rng.poisson(img_dir * 120.0)
        is_dir, n_eff = ph.detect_direct_fallback(img_dir, radius_um=600.0)
        self.assertTrue(is_dir)
        self.assertEqual(n_eff, ph.DIRECT_RAY_CAP)

    def test_blind_au_extractor_on_nominal_model(self):
        ph.ensure_setup()
        from mlm3.column_oracle.identifiability import NominalModel

        nm = NominalModel("L2")
        m = ph.TitanModelV2("L2")
        row = {
            "kind": "au",
            "specimen": True,
            "coil": ph.GUN,
            "drive": 0.0,
            "settings": {ph.C1: 0.0, ph.C2: 0.0, "diffraction_lens": 0.56},
            "up": False,
            "use_radius": False,
        }
        obs = ph.observe_v2(nm, row, "L2", binning=2)
        self.assertIn("au_pair1_um", obs)
        pred4 = m.predict_au(np.zeros(m.size), [row])[0]
        matched = ph._match_au_observation(obs, pred4)
        self.assertIsNotNone(matched)
        obs4, _, rel_err = matched
        self.assertLess(rel_err, 0.005)
        self.assertLess(np.linalg.norm(obs4[:2] - pred4[:2]), 8.0)

    def test_submission_validator(self):
        good = {
            "team": "Solo",
            "level": "L2",
            "seed": 735,
            "acquisitions": 101,
            "estimates": {"c3_lens": {"z_mm": [734.9, 0.2]}},
            "identifiability": {"c3_lens.z_mm": "well"},
        }
        cl._validate_submission(good, "L2", 735, 101, 3000)
        bad = dict(good, estimates={"c3_lens": {"z_mm": [734.9, -0.1]}})
        with self.assertRaises(ValueError):
            cl._validate_submission(bad, "L2", 735, 101, 3000)

    def test_direct_8192_fano_medium_radius(self):
        rng = np.random.default_rng(123)
        img_dir = np.zeros((256, 256), dtype=int)
        pts = np.round(rng.normal(128.0, 12.0, (8192, 2))).astype(int)
        pts = np.clip(pts, 0, 255)
        np.add.at(img_dir, (pts[:, 0], pts[:, 1]), 1)
        img_dir = rng.poisson(img_dir * 120.0)
        is_dir, n_eff = ph.detect_direct_fallback(img_dir, radius_um=380.0)
        self.assertTrue(is_dir)
        self.assertEqual(n_eff, ph.DIRECT_RAY_CAP)

        yy, xx = np.mgrid[:256, :256]
        rr = np.hypot(xx - 128, yy - 128)
        g = np.exp(-0.5 * (rr / 12.0) ** 2)
        lam = g * (float(img_dir.sum()) / float(g.sum()))
        img_poly = rng.poisson(lam)
        is_poly_dir, _ = ph.detect_direct_fallback(img_poly, radius_um=380.0)
        self.assertFalse(is_poly_dir)

    def test_ml_model_zero_leakage_and_blind_client_replay(self):
        import json
        import tempfile

        mod_path = pr.OUT_DIR / "models" / "ml_L2.json"
        if not mod_path.exists():
            self.skipTest("ml_L2.json not yet built")
        mod = json.loads(mod_path.read_text())
        self.assertIn("zero columnoracle", mod["zero_leakage_guarantee"].lower())
        self.assertGreater(mod["discrepancy_surrogate"]["n_gated_frames"], 0)
        for g in mod["discrepancy_surrogate"]["frames"].values():
            self.assertLess(g["oof_rms"], g["raw_rms"])

        meas_path = pr.RUN_DIR / "v4_dev12" / "L2" / "seed_735" / "measurements.json"
        if not meas_path.exists():
            self.skipTest("v4_dev12/L2/seed_735/measurements.json not present")

        class _MockBlindClient:
            def state(self):
                return {"level": "L2", "seed": 735}

            def info(self):
                return {"budget": 3000}

        with tempfile.TemporaryDirectory() as td:
            sub = cl.solve_blind_column(
                _MockBlindClient(),
                Path(td),
                team="TitanNextBlindTest",
                use_ml=True,
                replay_measurements=meas_path,
            )
            self.assertEqual(sub["level"], "L2")
            self.assertEqual(sub["seed"], 735)
            self.assertEqual(sub["images"], 236)
            self.assertAlmostEqual(sub["acquisitions"], round(226 / np.sqrt(2.0) + 10.0, 3), places=2)
            self.assertTrue((Path(td) / "submission.json").exists())
            self.assertTrue((Path(td) / "fit.json").exists())
            # Every identifiability verdict must match submitted sigma / prior_sigma
            m_l2 = ph.TitanModelV2("L2")
            for el, ps in sub["estimates"].items():
                for k, pair in ps.items():
                    sp = cl.prior_sigma(k, m_l2.m.public_nominal[el])
                    self.assertEqual(sub["identifiability"][f"{el}.{k}"], cl.classify_identifiability(pair[1], sp))


    def test_l3_v4_unique_centroid_settings_and_gated_ml2_signatures(self):
        import ml_module as mlm

        for lvl in ("L2", "L3"):
            sched = ph.design_v2(lvl)
            xy_rows = [r for r in sched if r["kind"] == "centroid"]
            import json
            mod = json.loads((pr.OUT_DIR / "models" / f"ml_{lvl}.json").read_text())
            sig_counts = {}
            for r in xy_rows:
                s = mlm.TitanMLRuntime._row_sig(r)
                sig_counts[s] = sig_counts.get(s, 0) + 1
            for fidx in mod["discrepancy_surrogate"]["frames"]:
                s = mlm.TitanMLRuntime._row_sig(xy_rows[int(fidx)])
                self.assertEqual(sig_counts[s], 1)

    def test_l3_v3_ml_bundle_post_bias_and_blind_client_replay(self):
        import json
        import tempfile

        mod_path = pr.OUT_DIR / "models" / "ml_L3.json"
        if not mod_path.exists():
            self.skipTest("ml_L3.json not yet built")
        mod = json.loads(mod_path.read_text())
        self.assertIn("zero columnoracle", mod["zero_leakage_guarantee"].lower())
        uc = mod["uncertainty_calibrator"]
        self.assertIn("post_bias_scales", uc)
        self.assertGreater(uc["oof_post_interval_ml"], uc["oof_post_interval_1_6x"])

        meas_path = pr.RUN_DIR / "v4_dev12" / "L3" / "seed_722" / "measurements.json"
        if not meas_path.exists():
            self.skipTest("v4_dev12/L3/seed_722/measurements.json not present")

        class _MockBlindL3Client:
            def state(self):
                return {"level": "L3", "seed": 722}

            def info(self):
                return {"budget": 3000}

        with tempfile.TemporaryDirectory() as td:
            sub = cl.solve_blind_column(
                _MockBlindL3Client(),
                Path(td),
                team="TitanNextBlindTestL3",
                use_ml=True,
                replay_measurements=meas_path,
            )
            self.assertEqual(sub["level"], "L3")
            self.assertEqual(sub["seed"], 722)
            self.assertEqual(sub["images"], 445)
            self.assertAlmostEqual(sub["acquisitions"], round(365 / np.sqrt(2.0) + 10.0 + 70 / 4.0, 3), places=2)
            self.assertTrue((Path(td) / "submission.json").exists())
            self.assertTrue((Path(td) / "fit.json").exists())
            m_l3 = ph.TitanModelV2("L3")
            for el, ps in sub["estimates"].items():
                for k, pair in ps.items():
                    sp = cl.prior_sigma(k, m_l3.m.public_nominal[el])
                    self.assertEqual(sub["identifiability"][f"{el}.{k}"], cl.classify_identifiability(pair[1], sp))


    def test_observe_v2_survives_oracle_acquire_exception(self):
        class _FlakyOracle:
            def reset(self): pass
            def set_specimen(self, _): pass
            def set_lens(self, *_): pass
            def set_deflector(self, *_): pass
            def acquire(self, *_, **__):
                raise ValueError("zero-size array to reduction operation maximum which has no identity")

        row = ph.design_v2("L2")[0]
        obs = ph.observe_v2(_FlakyOracle(), row, "L2", binning=2)
        self.assertEqual(obs["current"], 0.0)
        self.assertEqual(obs["cost"], 0.0)
        self.assertIn("acquire_error: ValueError", obs["rejected"])

    def test_url_parsing_and_column_client_construction(self):
        self.assertEqual(cl.parse_server_url("http://127.0.0.1:8790"), ("127.0.0.1", 8790))
        self.assertEqual(cl.parse_server_url("http://localhost:9001/"), ("localhost", 9001))
        self.assertEqual(cl.parse_server_url("127.0.0.1:8899"), ("127.0.0.1", 8899))
        self.assertEqual(cl.parse_server_url("http://127.0.0.1"), ("127.0.0.1", 8790))
        with self.assertRaises(ValueError):
            cl.parse_server_url("")
        # Verify ColumnClient instantiation succeeds without TypeError (the old bug)
        c = cl.connect_column_client("http://127.0.0.1:8790")
        self.assertEqual(c.url, "http://127.0.0.1:8790/call")

    def test_official_acquisition_cost_and_budget_sync(self):
        self.assertAlmostEqual(ph.acquisition_cost(0.01, 1), 1.0)
        self.assertAlmostEqual(ph.acquisition_cost(9.99, 1), 1.0)
        self.assertAlmostEqual(ph.acquisition_cost(10.0, 1), 2.0)
        self.assertAlmostEqual(ph.acquisition_cost(15.0, 1), 3.0)
        self.assertAlmostEqual(ph.acquisition_cost(0.01, 4), 0.5)
        self.assertAlmostEqual(ph.acquisition_cost(0.01, 16), 0.25)

        l2_cost = sum(int(r.get("reps", 1)) * ph.acquisition_cost(*ph.choose_exposure_and_binning(r, 2)) for r in ph.design_v2("L2"))
        l3_cost = sum(int(r.get("reps", 1)) * ph.acquisition_cost(*ph.choose_exposure_and_binning(r, 2)) for r in ph.design_v2("L3"))
        self.assertAlmostEqual(l2_cost, 226 / np.sqrt(2.0) + 10.0, places=6)
        self.assertAlmostEqual(l3_cost, 365 / np.sqrt(2.0) + 10.0 + 70 / 4.0, places=6)

        # Case 1: newer server returning authoritative budget_used in state()/info()
        class _NewServerMock:
            def __init__(self):
                self.acqs = 0
                self.bu = 0.0
            def state(self):
                return {"level": "L2", "seed": 3, "acquisitions": self.acqs, "budget_used": round(self.bu, 6)}
            def info(self):
                return {"budget": 3000.0, "acquisitions": self.acqs, "budget_used": round(self.bu, 6)}
            def acquire(self, exposure_s=0.01, binning=8):
                c = ph.acquisition_cost(exposure_s, binning)
                self.acqs += 1
                self.bu += c
                return {"cost": c, "budget_used": round(self.bu, 6)}

        bc_new = cl.BudgetedColumn(_NewServerMock(), budget=3000.0)
        bc_new.acquire(0.01, 2)
        bc_new.acquire(0.01, 16)
        bill_new = bc_new.billing_summary()
        self.assertEqual(bill_new["budget_source"], "server")
        self.assertEqual(bill_new["images"], 2)
        self.assertAlmostEqual(bill_new["budget_used"], 1 / np.sqrt(2.0) + 0.25, places=6)

        # Case 2: older server without budget_used field falls back to exact formula
        class _OldServerMock:
            def __init__(self):
                self.acqs = 0
            def state(self):
                return {"level": "L2", "seed": 3, "acquisitions": self.acqs}
            def info(self):
                return {"budget": 3000, "acquisitions": self.acqs}
            def acquire(self, exposure_s=0.01, binning=8):
                self.acqs += 1
                return {}

        bc_old = cl.BudgetedColumn(_OldServerMock(), budget=1.0)
        bc_old.acquire(0.01, 4)  # 0.5
        bc_old.acquire(0.01, 4)  # 1.0
        with self.assertRaises(RuntimeError):
            bc_old.acquire(0.01, 4)  # 1.5 > 1.0
        bill_old = bc_old.billing_summary()
        self.assertEqual(bill_old["budget_source"], "client_formula")
        self.assertEqual(bill_old["images"], 2)
        self.assertAlmostEqual(bill_old["budget_used"], 1.0, places=6)

    def test_identifiability_validator_enforces_sigma_over_prior_consistency(self):
        nom = {"c3_lens": {"z_mm": 735.0, "half_width_mm": 10.0, "gain": 1.0}}
        hidden = {"c3_lens": ["z_mm", "half_width_mm", "gain"]}
        good = {
            "team": "Solo",
            "level": "L2",
            "seed": 3,
            "acquisitions": 71.418,
            "images": 101,
            "seconds": 12.3,
            "estimates": {
                "c3_lens": {
                    "z_mm": [735.0, 0.10],         # 0.10 / 2.0 = 0.05 -> well
                    "half_width_mm": [10.0, 0.30], # 0.30 / 1.5 = 0.20 -> coarse
                    "gain": [1.0, 0.04],           # 0.04 / 0.05 = 0.80 -> not
                }
            },
            "identifiability": {
                "c3_lens.z_mm": "well",
                "c3_lens.half_width_mm": "coarse",
                "c3_lens.gain": "not",
            },
        }
        cl._validate_submission(good, "L2", 3, 71.418, 3000.0, nominal=nom, hidden=hidden)
        bad_id = dict(good, identifiability=dict(good["identifiability"], **{"c3_lens.half_width_mm": "well"}))
        with self.assertRaises(ValueError):
            cl._validate_submission(bad_id, "L2", 3, 71.418, 3000.0, nominal=nom, hidden=hidden)

    def test_solve_entrypoint_zero_truth_or_score_references_and_file_output(self):
        import json
        import tempfile

        src = (ROOT / "tools" / "titan_next" / "solve.py").read_text()
        tree = ast.parse(src)
        names = {
            node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
        } | {
            node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
        }
        self.assertNotIn("truth", names)
        self.assertNotIn("score", names)

        meas_path = pr.RUN_DIR / "v4_dev12" / "L2" / "seed_735" / "measurements.json"
        if not meas_path.exists():
            self.skipTest("v4_dev12/L2/seed_735/measurements.json not present")

        class _MockOutFileClient:
            def state(self):
                return {"level": "L2", "seed": 735}
            def info(self):
                return {"budget": 3000.0}

        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "L2_735.json"
            sub = cl.solve_blind_column(
                _MockOutFileClient(),
                out_dir=None,
                out_file=out_json,
                team="OfficialFileTest",
                use_ml=True,
                replay_measurements=meas_path,
                expected_level="L2",
                expected_seed=735,
            )
            self.assertTrue(out_json.is_file())
            loaded = json.loads(out_json.read_text())
            self.assertEqual(set(loaded.keys()), {"team", "level", "seed", "acquisitions", "images", "seconds", "estimates", "identifiability"})
            self.assertEqual(loaded["images"], 236)
            self.assertEqual(loaded["acquisitions"], sub["acquisitions"])


    def test_zero_sklearn_inference_import_and_runtime(self):
        import subprocess

        clean_py = ROOT / "runs" / "titan_next" / "clean_venv" / "bin" / "python"
        py_exe = str(clean_py) if clean_py.is_file() else sys.executable
        code = (
            "import sys; sys.modules['sklearn'] = None; "
            f"sys.path.insert(0, {str(ROOT / 'tools' / 'titan_next')!r}); "
            "import oracle_compat, l1_solver, physics, ml_module, client, solve; "
            "rt2 = ml_module.TitanMLRuntime.load('L2'); "
            "rt3 = ml_module.TitanMLRuntime.load('L3'); "
            "assert rt2.calibration_gate == {'pre_bias': True, 'post_bias': True}; "
            "assert rt3.calibration_gate == {'pre_bias': True, 'post_bias': True}; "
            "print('OK')"
        )
        cp = subprocess.run([py_exe, "-c", code], capture_output=True, text=True, check=True)
        self.assertEqual(cp.stdout.strip(), "OK")

    def test_offline_oof_calibration_gate_l2_and_l3(self):
        import ml_module as mlm

        rt2 = mlm.TitanMLRuntime.load("L2")
        rt3 = mlm.TitanMLRuntime.load("L3")
        self.assertTrue(rt2.calibration_gate["pre_bias"])
        self.assertTrue(rt2.calibration_gate["post_bias"])
        self.assertTrue(rt3.calibration_gate["pre_bias"])
        self.assertTrue(rt3.calibration_gate["post_bias"])

        keys = [("c3_lens", "z_mm"), ("c3_lens", "gain")]
        std_raw = np.array([0.05, 0.04], dtype=float)
        # v4: Both L2 and L3 pass offline LOCO-CV gate -> apply learned post_bias_scales
        out_l2 = rt2.calibrate_sigma_post_bias(keys, np.zeros(2), std_raw, {"xy_rms": 1.0, "au_rms": 1.0})
        self.assertFalse(np.allclose(out_l2, 1.6 * std_raw))
        # High xy_rms triggers conservative rms_guard > 1.0
        out_l2_hi = rt2.calibrate_sigma_post_bias(keys, np.zeros(2), std_raw, {"xy_rms": 1.62, "au_rms": 1.0})
        np.testing.assert_allclose(out_l2_hi, out_l2 * (1.62 / 1.35), rtol=1e-9)
        # L3 gate is True -> must apply learned post_bias_scales (different from 1.6x)
        out_l3 = rt3.calibrate_sigma_post_bias(keys, np.zeros(2), std_raw, {"xy_rms": 1.0, "au_rms": 1.0})
        self.assertFalse(np.allclose(out_l3, 1.6 * std_raw))

    def test_v4_exact_map_defect_correction_and_paraxial_stability(self):
        m = ph.TitanModelV2("L3")
        sched = ph.design_v2("L3")
        xy_rows = [r for r in sched if r["kind"] == "centroid"][:4]
        rad_rows = [r for r in sched if r["kind"] == "centroid" and r.get("use_radius")][:2]
        au_rows = [r for r in sched if r["kind"] == "au"][:2]
        xy, au, rad, hash_sig_xy, hash_rad_bad = m.predict_exact_maps(np.zeros(m.size), xy_rows, au_rows, rad_rows)
        self.assertEqual(xy.shape, (4, 2))
        self.assertEqual(au.shape, (2, 4))
        self.assertEqual(rad.shape, (2,))
        self.assertEqual(hash_sig_xy.shape, (4,))
        self.assertEqual(hash_rad_bad.shape, (2,))
        self.assertTrue(np.all(np.isfinite(xy)))
        self.assertTrue(np.all(np.isfinite(hash_sig_xy)))
        ray_xy = m.predict_xy(np.zeros(m.size), xy_rows)
        self.assertLess(float(np.max(np.abs(ray_xy - xy))), 25.0)

    def test_soft_non_convergence_graceful_degradation(self):
        nom = {"c3_lens": {"z_mm": 735.0, "gain": 1.0}}
        sub_raw = {"estimates": {"c3_lens": {"z_mm": [735.2, 0.2], "gain": [1.01, 0.04]}}, "identifiability": {}}
        diag = {"converged": False, "x_hat": [0.1, 0.2], "xy_rms": 2.1}
        cl._handle_non_converged(sub_raw, diag, nom, "L2", 999)
        self.assertTrue(diag["degraded_non_converged"])
        self.assertAlmostEqual(sub_raw["estimates"]["c3_lens"]["z_mm"][1], 0.30, places=6)
        # Capped at prior_sigma (0.05 for gain: 0.04 * 1.5 = 0.06 -> capped at 0.05)
        self.assertAlmostEqual(sub_raw["estimates"]["c3_lens"]["gain"][1], 0.05, places=6)

        # Catastrophic NaN or huge xy_rms must still raise RuntimeError
        bad_diag = {"converged": False, "x_hat": [float("nan"), 0.0], "xy_rms": 1.0}
        with self.assertRaises(RuntimeError):
            cl._handle_non_converged(sub_raw, bad_diag, nom, "L2", 999)
        hi_rms_diag = {"converged": False, "x_hat": [0.1, 0.2], "xy_rms": 25.0}
        with self.assertRaises(RuntimeError):
            cl._handle_non_converged(sub_raw, hi_rms_diag, nom, "L2", 999)

    def test_l1_solver_survives_single_frame_acquire_error_and_zero_oracle_ast(self):
        import l1_solver

        for fname in ("l1_solver.py", "oracle_compat.py"):
            src = (ROOT / "tools" / "titan_next" / fname).read_text()
            tree = ast.parse(src)
            names = {
                node.id for node in ast.walk(tree) if isinstance(node, ast.Name)
            } | {
                node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)
            }
            self.assertNotIn("ColumnOracle", names)
            self.assertNotIn("truth", names)
            self.assertNotIn("score", names)

        class _FlakyL1Col:
            def __init__(self):
                self.acqs = 0
            def state(self):
                return {"level": "L1", "seed": 7, "acquisitions": self.acqs}
            def info(self):
                return {"budget": 3000}
            def reset(self): pass
            def set_specimen(self, _): pass
            def set_lens(self, *_): pass
            def set_deflector(self, *_): pass
            def acquire(self, *_, **__):
                raise ValueError("clipped all rays")

        rec = l1_solver.acquire(_FlakyL1Col(), compact=False)
        self.assertEqual(len(rec["rows"]), 59)
        self.assertTrue(all(str(r.get("rejected", "")).startswith("acquire_error: ValueError") for r in rec["rows"]))

    def test_standalone_bundle_parity_and_self_contained_ast(self):
        import hashlib

        bdir = ROOT / "tools" / "titan_next" / "submission_bundle"
        self.assertTrue((bdir / "solve.py").is_file())
        self.assertTrue((bdir / "models" / "ml_L2.json").is_file())
        self.assertTrue((bdir / "models" / "ml_L3.json").is_file())
        for fname in ("solve.py", "client.py", "physics.py", "ml_module.py", "l1_solver.py", "oracle_compat.py"):
            src_h = hashlib.sha256((ROOT / "tools" / "titan_next" / fname).read_bytes()).hexdigest()
            dst_h = hashlib.sha256((bdir / fname).read_bytes()).hexdigest()
            self.assertEqual(src_h, dst_h, f"Bundle drift detected for {fname}")
            tree = ast.parse((bdir / fname).read_text())
            # Zero top-level sklearn, titan_l1, titan_extended, or protocol imports
            for node in tree.body:
                if isinstance(node, ast.Import):
                    mods = {a.name for a in node.names}
                    self.assertTrue(mods.isdisjoint({"sklearn", "titan_l1", "titan_extended", "protocol"}))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, {"sklearn", "titan_l1", "titan_extended", "protocol"})

    def test_edmore_only_tem_twin3_fallback_without_mlm3(self):
        import os
        import subprocess

        edmore = ROOT / "external" / "verified" / "EDMORE"
        if not (edmore / "vendor" / "talos-twin" / "tem_twin3").is_dir():
            self.skipTest("EDMORE not present")
        bdir = ROOT / "tools" / "titan_next" / "submission_bundle"
        clean_py = ROOT / "runs" / "titan_next" / "clean_venv" / "bin" / "python"
        py_exe = str(clean_py) if clean_py.is_file() else sys.executable
        env = dict(os.environ)
        env["EDMORE"] = str(edmore)
        env["PYTHONPATH"] = f"{edmore / 'vendor' / 'talos-twin'}:{edmore / 'vendor' / 'emtwin'}"
        code = (
            "import sys\n"
            "assert 'mlm3' not in sys.modules\n"
            "try:\n"
            "    import mlm3\n"
            "    raise AssertionError('mlm3 should not be importable')\n"
            "except ImportError:\n"
            "    pass\n"
            f"sys.path.insert(0, {str(bdir)!r})\n"
            "import l1_solver, physics, client\n"
            "p = l1_solver.Projection()\n"
            "m2 = physics.TitanModelV2('L2')\n"
            "c = client.connect_column_client('http://127.0.0.1:8790')\n"
            "assert len(p.keys) == 18 and len(m2.keys) == 33 and c.url == 'http://127.0.0.1:8790/call'\n"
            "print('TEM_TWIN3_OK')\n"
        )
        cp = subprocess.run([py_exe, "-c", code], cwd="/tmp", env=env, capture_output=True, text=True, check=True)
        self.assertEqual(cp.stdout.strip(), "TEM_TWIN3_OK")


if __name__ == "__main__":
    unittest.main()
