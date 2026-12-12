"""WEC-Sim_Applications/PTO-Sim/OSWEC/OSWEC_Hydraulic_Crank_PTO -- OSWEC flap with a slider-crank
hydraulic PTO (see ``../_oswec_common.py`` for the Simulink-to-Python mapping).

The library 'Rotary to Linear Crank' block maps the flap rotation q to the piston stroke ``x(q)``
and the piston force F to the joint torque ``T = F/|cos g| (cos g c cos q - sin g c sin q)`` with
``cos g = -sqrt(1 - s^2)``, i.e. ``T = -F dx/dq`` -- the opposite sign of the adjustable rod
(``T = +F dl/dq``). Ported as is; the check below documents that the work done by the
actuation torque is the *negative* of the work done on the piston.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _oswec_common import run_oswec  # noqa: E402
from _ptosim_common import cli  # noqa: E402

APP = "PTO-Sim/OSWEC/OSWEC_Hydraulic_Crank_PTO"
SLOW = False


def main(short=False, outdir=None, show=False):
    case, out, net, res = run_oswec(APP, __file__, short, outdir, show)
    print(f"joint work {res['joint_work']:.6g} J, work on piston {res['W_piston']:.6g} J")
    assert abs(res["joint_work"] + res["W_piston"]) <= 1e-3 * abs(res["W_piston"]), res
    return res


if __name__ == "__main__":
    cli(main)
