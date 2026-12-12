"""WEC-Sim_Applications/PTO-Sim/OSWEC/OSWEC_Hydraulic_PTO -- OSWEC flap with an adjustable-rod
hydraulic PTO (see ``../_oswec_common.py`` for the Simulink-to-Python mapping).

The 'Rotary to Linear Adjustable Rod' converts the flap rotation q into the rod length change
``l(q) - rodInit`` and the piston force F into the joint torque ``T = F dl/dq`` (power conserving:
the work done by the actuation torque equals the work done on the piston, checked below).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oswec_common import run_oswec  # noqa: E402
from _ptosim_common import cli  # noqa: E402

APP = "PTO-Sim/OSWEC/OSWEC_Hydraulic_PTO"
SLOW = False


def main(short=False, outdir=None, show=False):
    case, out, net, res = run_oswec(APP, __file__, short, outdir, show)
    # adjustable rod: joint work == piston work (T = F dl/dq)
    assert abs(res["joint_work"] - res["W_piston"]) <= 1e-3 * abs(res["W_piston"]), res
    return res


if __name__ == "__main__":
    cli(main)
