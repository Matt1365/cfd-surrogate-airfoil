"""Tests of the case set-up and result parsing of the OpenFOAM sweep (no OpenFOAM needed)."""
import importlib.util
import math
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("sweep", ROOT / "scripts" / "sweep.py")
sweep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sweep)


def test_case_name_is_unique_and_sortable():
    assert sweep.case_name(4, 30) == "ap04.00_U030.0"
    assert sweep.case_name(-2.5, 20) == "am02.50_U020.0"


@pytest.mark.parametrize("alpha, speed", [(0.0, 20.0), (6.0, 30.0), (-4.0, 25.0)])
def test_prepare_sets_inflow_and_force_directions(tmp_path, monkeypatch, alpha, speed):
    monkeypatch.setattr(sweep, "SWEEP", tmp_path)
    case = sweep.prepare(alpha, speed)
    txt = (case / "0" / "U").read_text()
    ux, uy = map(float, re.search(r"internalField\s+uniform\s+\(([-\d.]+) ([-\d.]+) 0\);", txt).groups())
    assert math.isclose(math.hypot(ux, uy), speed, rel_tol=1e-6)
    assert math.isclose(math.degrees(math.atan2(uy, ux)), alpha, abs_tol=1e-4)
    fc = (case / "system" / "forceCoeffs").read_text()
    lift = [float(v) for v in re.search(r"liftDir\s+\(([^)]*)\)", fc).group(1).split()]
    drag = [float(v) for v in re.search(r"dragDir\s+\(([^)]*)\)", fc).group(1).split()]
    assert abs(sum(a * b for a, b in zip(lift, drag))) < 1e-6           # perpendicular
    assert math.isclose(math.hypot(*drag[:2]), 1.0, rel_tol=1e-6)
    assert (case / "constant" / "polyMesh").exists()


def test_read_case_takes_last_coefficients(tmp_path):
    d = tmp_path / "postProcessing" / "forceCoeffs1" / "0"
    d.mkdir(parents=True)
    lines = ["# Force coefficients", "# Time Cd Cs Cl CmRoll CmPitch CmYaw"]
    lines += [f"{i} {0.01 + 1e-5 * i:.6f} 0 {0.5 + 1e-4 * i:.6f} 0 -0.05 0" for i in range(1, 101)]
    (d / "coefficient.dat").write_text("\n".join(lines) + "\n")
    (tmp_path / "log.simpleFoam").write_text("SIMPLE solution converged in 100 iterations\n")
    r = sweep.read_case(tmp_path)
    assert r["iterations"] == 100 and r["converged"]
    assert math.isclose(r["Cl"], 0.51) and math.isclose(r["Cd"], 0.011)
    assert math.isclose(r["Cl_range_last50"], 49e-4, rel_tol=1e-6)


def test_read_case_without_results_returns_none(tmp_path):
    assert sweep.read_case(tmp_path) is None
