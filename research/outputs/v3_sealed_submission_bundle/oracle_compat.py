"""Compatibility layer for MLM3_Challenges (`mlm3`) and EDMORE (`tem_twin3`) column_oracle imports.

Strictly public-API & nominal-model only: NEVER imports ColumnOracle, truth(), or score().
Works identically in a standalone submission directory, in this repo, or in an organiser
environment providing either `mlm3` or `tem_twin3` (via PYTHONPATH or $EDMORE).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Published 1-sigma prior spread of as-built deviations (official challenge README & solve.py).
PRIOR = {
    "z_mm": 2.0,
    "half_width_rel": 0.15,
    "gain": 0.05,
    "hysteresis": 0.002,
    "deflector_gain_rel": 0.10,
    "rotation_deg": 5.0,
}

# Gold [001] {200} lattice plane spacing in metres (public calibration specimen specification).
DEFAULT_CRYSTAL_D_M = 0.2039e-9


def prior_sigma(key: str, nom_el: dict) -> float:
    """Public 1-sigma prior spread for parameter `key` of element nominal dict `nom_el`."""
    return {
        "z_mm": PRIOR["z_mm"],
        "half_width_mm": PRIOR["half_width_rel"] * float(nom_el.get("half_width_mm", 1.0)),
        "gain": PRIOR["gain"],
        "hysteresis": PRIOR["hysteresis"],
        "gain_mT_per_unit": PRIOR["deflector_gain_rel"] * float(nom_el.get("gain_mT_per_unit", 0.1)),
        "rotation_deg": PRIOR["rotation_deg"],
    }[key]


def nominal_value(key: str, nom_el: dict) -> float:
    """Public nominal value for parameter `key` of element nominal dict `nom_el`."""
    if key == "hysteresis":
        return 0.0
    if key == "gain":
        return float(nom_el.get("gain", 1.0))
    return float(nom_el.get(key, 0.0))


def _add_path(path: Path) -> None:
    if path.is_dir():
        s = str(path)
        if s not in sys.path:
            sys.path.insert(0, s)


def setup_oracle_paths() -> None:
    """Ensure either `mlm3.column_oracle` or `tem_twin3.column_oracle` + `emtwin` are importable."""
    # 1. If already importable (e.g. organiser environment), ensure emtwin is also wired if $EDMORE is set
    edmore_env = os.environ.get("EDMORE")
    if edmore_env:
        ed = Path(edmore_env)
        _add_path(ed / "vendor" / "talos-twin")
        _add_path(ed / "vendor" / "emtwin")

    try:
        from mlm3 import edmore as _edmore
        _edmore.setup()
    except ImportError:
        pass
    try:
        import mlm3.column_oracle  # noqa: F401
        import emtwin.RaySim  # noqa: F401
        return
    except ImportError:
        pass
    try:
        import tem_twin3.column_oracle  # noqa: F401
        import emtwin.RaySim  # noqa: F401
        return
    except ImportError:
        pass

    # 2. Search ancestor directories for MLM3_Challenges, EDMORE, or external/verified layouts
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "mlm3" / "column_oracle").is_dir():
            _add_path(p)
        if (p / "vendor" / "talos-twin" / "tem_twin3").is_dir():
            _add_path(p / "vendor" / "talos-twin")
            _add_path(p / "vendor" / "emtwin")
        verified = p / "external" / "verified"
        if (verified / "MLM3_Challenges").is_dir() and (verified / "EDMORE").is_dir():
            os.environ.setdefault("EDMORE", str(verified / "EDMORE"))
            _add_path(verified / "MLM3_Challenges")
            _add_path(verified / "EDMORE" / "vendor" / "talos-twin")
            _add_path(verified / "EDMORE" / "vendor" / "emtwin")
            break
        if (p / "EDMORE" / "vendor" / "talos-twin" / "tem_twin3").is_dir():
            os.environ.setdefault("EDMORE", str(p / "EDMORE"))
            _add_path(p / "EDMORE" / "vendor" / "talos-twin")
            _add_path(p / "EDMORE" / "vendor" / "emtwin")

    try:
        from mlm3 import edmore as _edmore
        _edmore.setup()
    except ImportError:
        pass


def import_column_client():
    """Return ColumnClient from `mlm3.column_oracle.client` or `tem_twin3.column_oracle.client`."""
    setup_oracle_paths()
    try:
        from mlm3.column_oracle.client import ColumnClient
        return ColumnClient
    except ImportError:
        from tem_twin3.column_oracle.client import ColumnClient
        return ColumnClient


def import_nominal_model():
    """Return (NominalModel, CAMERA) from `mlm3` or `tem_twin3`."""
    setup_oracle_paths()
    try:
        from mlm3.column_oracle.identifiability import CAMERA, NominalModel
        return NominalModel, CAMERA
    except ImportError:
        from tem_twin3.column_oracle.identifiability import CAMERA, NominalModel
        return NominalModel, CAMERA


def import_crystal_d_m() -> float:
    """Return public Au {200} crystal spacing CRYSTAL_D_M from `mlm3`, `tem_twin3`, or published constant."""
    setup_oracle_paths()
    try:
        from mlm3.column_oracle.oracle import CRYSTAL_D_M
        return float(CRYSTAL_D_M)
    except ImportError:
        try:
            from tem_twin3.column_oracle.oracle import CRYSTAL_D_M
            return float(CRYSTAL_D_M)
        except ImportError:
            return float(DEFAULT_CRYSTAL_D_M)
