"""Markdown tables of the Triton validation pages, regenerated from the JSON assets.

    python examples/validation/triton_doc_tables.py variants 30 base,wp4,wp1_ring,wp1,wp1_cv
    python examples/validation/triton_doc_tables.py variants 20 base,wp4,wp1_plate,wp1,wp1_cv
    python examples/validation/triton_doc_tables.py variants 20 wp4,wp4_cv,wp4_oos,wp1,wp1_cv,wp1_oos 6,15,16,17,19
    python examples/validation/triton_doc_tables.py ensemble
    python examples/validation/triton_doc_tables.py replay

``variants``: std-ratio and correlation tables of ``comparison.json`` (``variant_table``);
``ensemble``: the coverage tables of ``ensemble.json``; ``replay``: the PTO-replay summary of
``pto_replay.json``.  Every number in those tables on ``docs/validation/triton.md`` and
``triton_wep.md`` comes from these functions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[2] / "docs" / "assets"
LABEL = {"heave": "heave", "pitch": "pitch", "surge": "surge", "payout_bow": "bow payout",
         "payout_port": "port payout", "payout_stern": "stern payout", "tension_bow": "bow tension",
         "tension_port": "port tension", "tension_stern": "stern tension", "mooring_bow": "bow mooring",
         "power": "mean power", "max_tension": "max tension", "roll": "roll", "mooring_1": "mooring 1",
         "max_tension_bow": "max bow tension"}
ENS = {"heave_std": "heave", "pitch_std": "pitch", "surge_std": "surge", "payout_bow_std": "bow payout",
       "payout_port_std": "port payout", "tension_bow_std": "bow tension", "tension_port_std": "port tension",
       "mooring_bow_std": "bow mooring", "mooring_1_std": "mooring 1", "power": "mean power",
       "max_tension": "max tension", "pitch_std_wf": "pitch (wf)", "payout_bow_std_wf": "bow payout (wf)",
       "payout_port_std_wf": "port payout (wf)", "tension_bow_std_wf": "bow tension (wf)",
       "tension_port_std_wf": "port tension (wf)", "T_pp_bow": "bow tension pk-pk", "x_pp_bow": "bow payout pk-pk"}


def variant_table(path, versions, corr=False, runs=None):
    vt = json.loads(Path(path).read_text())["variant_table"]
    runs = runs or list(vt[versions[0]])
    keys = list(vt[versions[0]][runs[0]])
    chans = [k[:-5] for k in keys if k.endswith("_corr")] if corr else [k for k in keys if not k.endswith("_corr")]
    out = ["| Channel (" + " / ".join(runs) + ") | " + " | ".join(f"`{v}`" for v in versions) + " |",
           "|---|" + "---|" * len(versions)]
    for c in chans:
        key = c + "_corr" if corr else c
        cells = [" / ".join("–" if vt[v].get(r, {}).get(key) is None else f"{vt[v][r][key]:.2f}" for r in runs)
                 for v in versions]
        out.append(f"| {LABEL.get(c, c)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def ensemble_table(runs, d):
    cov = d["coverage"]
    out = ["| Output | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
    for k in cov[runs[0]]:
        cells = []
        for r in runs:
            c = cov[r][k]
            m = c["measured"]
            cells.append(f"{c['lo'] / m:.2f}–{c['hi'] / m:.2f} ({c['median'] / m:.2f}) **{'in' if c['inside'] else 'out'}**")
        out.append(f"| {ENS.get(k, k)} | " + " | ".join(cells) + " |")
    out.append("| **inside the band** | " + " | ".join(
        f"**{d['summary'][r]['n_inside']} / {d['summary'][r]['n']}**" for r in runs) + " |")
    return "\n".join(out)


def replay_table():
    d = json.loads((ASSETS / "triton" / "pto_replay.json").read_text())["runs"]
    groups = {"WT16–18": ("WT16", "WT17", "WT18"), "WT23–25": ("WT23", "WT24", "WT25"),
              "WT26–28": ("WT26", "WT27", "WT28")}
    out = ["| Runs | payout-rate std ratio | correlation | damper power ratio, total |", "|---|---|---|---|"]
    for g, runs in groups.items():
        v = [t["v_std_ratio"] for r in runs for t in d[r].values()]
        c = [t["v_corr"] for r in runs for t in d[r].values()]
        p = [sum(t["power_replay"] for t in d[r].values()) / sum(t["power_meas"] for t in d[r].values()) for r in runs]
        out.append(f"| {g} | {min(v):.2f}–{max(v):.2f} | {min(c):.2f}–{max(c):.2f} | {min(p):.2f}–{max(p):.2f} |")
    return "\n".join(out)


def main():
    what = sys.argv[1]
    if what == "variants":
        p = ASSETS / ("triton/comparison.json" if sys.argv[2] == "30" else "triton_wep/comparison.json")
        vs = sys.argv[3].split(",")
        runs = sys.argv[4].split(",") if len(sys.argv) > 4 else None
        print(variant_table(p, vs, runs=runs), "", variant_table(p, vs, corr=True, runs=runs), sep="\n")
    elif what == "ensemble":
        d = json.loads((ASSETS / "triton" / "ensemble.json").read_text())
        for runs in (["WT16", "WT17", "WT18"], ["T15", "T19"], ["WT23", "WT24"]):
            print(ensemble_table(runs, d), "", sep="\n")
    elif what == "replay":
        print(replay_table())


if __name__ == "__main__":
    main()
