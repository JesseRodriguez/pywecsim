"""Multiple_Condition_Runs/RM3_MCROPT2: RM3 power matrix with wecSimMCR.

Cases are defined by the wave-statistics table `simu.mcrExcelFile = 'waveStatistic.xlsx'` (every (H, T) cell > 0) x `pto(1).damping` array
(8 cases: H in {1.5, 2.5} m x T in {6, 8} s x C_PTO in {1.2e6, 2.4e6} N/(m/s)).
Port of ``cd RM3_MCROPT2; wecSimMCR`` + userDefinedFunctionsMCR.m (see ../_mcr_common.py).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if p.name == "applications")))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import cli  # noqa: E402
from _mcr_common import check_power_matrix, plot_power_matrices, run_mcr  # noqa: E402

SUB = "RM3_MCROPT2"


def main(short=False, outdir=None, show=False) -> dict:
    mcr, _ = run_mcr(SUB, short=short)
    ratio = check_power_matrix(mcr)
    plot_power_matrices(mcr, __file__, outdir, show)
    out = {"n_cases": len(mcr["Avgpower"]), "H2_ratio_mean": float(ratio.mean())}
    for i, p in enumerate(mcr["Avgpower"], start=1):
        out[f"Avgpower_{i}"] = float(p)
    return out


if __name__ == "__main__":
    cli(main)
