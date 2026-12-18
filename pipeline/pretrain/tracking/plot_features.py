"""
Input-feature distributions, CLD vs IDEA, as the MODEL sees them (post-scaling output of
data.py::featurize). One PDF per feature (index 0-16) and one role-occupancy chart (the role
one-hot), into --out.

  python plot_features.py --cld <cld_chunk.parquet> --idea <idea_chunk.parquet> \
      [--cld-label "CLD (tt, 365 GeV)"] [--idea-label "IDEA (Z->qq, 91 GeV)"] [--out DIR]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import NFEAT, NROLE, load_parquet

# index -> (short name for filename, x-axis label as fed to the model)
FEAT = {
    0: ("x", "hit $x$ / 1000 [m]"), 1: ("y", "hit $y$ / 1000 [m]"),
    2: ("z", "hit $z$ / 1000 [m]"), 3: ("r", "hit $r$ / 1000 [m]"),
    4: ("sinphi", r"$\sin\varphi$"), 5: ("cosphi", r"$\cos\varphi$"),
    6: ("eta", r"$\eta$ / 3"),
    7: ("du", r"$\sigma_u \times 100$ (silicon)"), 8: ("dv", r"$\sigma_v \times 100$ (silicon)"),
    9: ("dw", r"$\sigma_w \times 100$ (silicon)"),
    10: ("drift_err", r"drift-distance error $\times 100$ (wire)"),
    11: ("alongwire_err", "along-wire error / 100 (wire)"),
    12: ("stereo", "wire stereo angle [rad]"),
    13: ("sin_wireazim", r"$\sin$(wire azimuth) $\cdot$ mod."),
    14: ("cos_wireazim", r"$\cos$(wire azimuth) $\cdot$ mod."),
    15: ("drift", "drift distance / 10 (wire)"),
    16: ("modality", "modality (0 = silicon, 1 = wire)"),
}
ROLES = ["vtx barrel", "vtx endcap", "inner trk b", "inner trk e",          # schema.ROLES
         "outer trk b", "outer trk e", "drift chamber", "Si wrap b", "Si wrap e"]
ROLE0 = NFEAT - NROLE                          # first column of the role one-hot
assert len(FEAT) == ROLE0 and len(ROLES) == NROLE


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cld", required=True)
    ap.add_argument("--idea", required=True)
    ap.add_argument("--max-events", type=int, default=200)
    ap.add_argument("--cld-label", default=r"CLD  ($t\bar{t}$, 365 GeV)")
    ap.add_argument("--idea-label", default=r"IDEA  ($Z\to q\bar{q}$, 91 GeV)")
    ap.add_argument("--out", default="input_feat")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    X = {}
    for key, path in [("CLD", args.cld), ("IDEA", args.idea)]:
        evs = load_parquet(path)[: args.max_events]
        X[key] = np.concatenate([e["x"] for e in evs])
        print(f"{key}: {len(evs)} events, {len(X[key])} hits")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 17, "axes.labelsize": 19, "legend.fontsize": 15,
                         "xtick.labelsize": 15, "ytick.labelsize": 15})
    C = {"CLD": "#1f77b4", "IDEA": "#d62728"}
    LBL = {"CLD": args.cld_label, "IDEA": args.idea_label}

    for i, (short, lab) in FEAT.items():
        v = {k: X[k][:, i] for k in X}
        allv = np.concatenate(list(v.values()))
        lo, hi = np.percentile(allv, [0.2, 99.8])
        if hi - lo < 1e-9:
            lo, hi = lo - 0.5, hi + 0.5
        bins = np.linspace(lo, hi, 80)
        fig, ax = plt.subplots(figsize=(6.4, 5.0))
        for k in ("CLD", "IDEA"):
            ax.hist(v[k], bins=bins, density=True, histtype="step",
                    lw=2.2, color=C[k], label=LBL[k])
        ax.set_xlabel(lab)
        ax.set_ylabel("hit density")
        ax.set_yscale("log")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"feat_{i:02d}_{short}.pdf"))
        plt.close(fig)

    # role one-hot block: occupancy fractions per detector
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    w = 0.38
    xs = np.arange(NROLE)
    for off, k in [(-w / 2, "CLD"), (w / 2, "IDEA")]:
        frac = X[k][:, ROLE0:].mean(axis=0)
        ax.bar(xs + off, frac, width=w, color=C[k], label=LBL[k])
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{j}: {ROLES[j]}" for j in range(NROLE)], fontsize=13,
                       rotation=35, ha="right")
    ax.set_ylabel("fraction of hits")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 1.5)
    ax.legend(frameon=False)
    ax.set_xlabel(f"detector-global role id (one-hot, features {ROLE0}-{NFEAT - 1})")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"feat_{ROLE0}_{NFEAT - 1}_roles.pdf"))
    plt.close(fig)
    print(f"wrote {len(FEAT)+1} PDFs -> {args.out}")


if __name__ == "__main__":
    main()
