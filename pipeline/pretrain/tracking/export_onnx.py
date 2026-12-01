"""
[T] for deployment: a trained checkpoint as one ONNX graph that maps the canonical hit columns
of one event to a track-slot id per hit, for an inference outside PyTorch (ONNX Runtime, as in
a Key4hep algorithm). The graph contains the feature definition (data.featurize_t), the model
and the decision rule (model.decide), so that a caller only fills the columns, which is the
detector's adapter (postprocessing/), and groups the hits by slot into tracks. A model retrained
with other features or thresholds is then a new file and no change on the caller's side.

  inputs   cols[N, 21] float32  the canonical columns of data.FEAT_COLS, in that order and in
                                the units of postprocessing/schema.py
           thr, k, p_hi, floor  0-d float32: the decision rule (TrackFormer.assign); k = inf
                                disables the rescue, k, p_hi, floor = 4, 0.95, 0.05 is the CLD
                                setting of eval.py and genfit/export_infer.py
  output   slot[N] int64        track-slot id, -1 = background

`check` compares ONNX Runtime with the PyTorch path of genfit/export_infer.py (features in
float64, then the model in float32) on canonical chunks, hit by hit, and times both on one
CPU thread. The two agree to rounding (the graph computes the features in float32, and the
kernels differ), so a hit can change track only where a probability lies at a threshold of the
rule: the table reports the largest, over the events with differing hits, of the smallest
distance of a PyTorch probability involved to its threshold (margin()).

  python export_onnx.py export --ckpt runs/t_cld_all/ep_019.pt --out t_cld_all.onnx
  python export_onnx.py check --onnx t_cld_all.onnx --ckpt runs/t_cld_all/ep_019.pt \\
      --inputs '<derived>/cld_ttbar/chunk_00000.parquet' --events 200 --rescue 4,0.95,0.05 --outdir onnx_check/
"""
import argparse
import hashlib
import os
import subprocess
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import FEAT_COLS, NROLE, featurize, featurize_t
from model import decide, load_checkpoint

INPUTS = ["cols", "thr", "k", "p_hi", "floor"]


class Deployed(torch.nn.Module):
    """canonical columns -> per-hit slot id: featurize_t, TrackFormer, decide."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, cols, thr, k, p_hi, floor):
        x, etaphi = featurize_t(cols)
        act, A, _, _ = self.model(x, etaphi)
        return decide(act, A, thr, k, p_hi, floor)


def rule_args(thr, rescue):
    k, p_hi, floor = rescue if rescue is not None else (np.inf, 1.0, 1.0)
    return [np.array(v, np.float32) for v in (thr, k, p_hi, floor)]


def parse_rescue(s):
    return tuple(float(v) for v in s.split(",")) if s else None


def export(args):
    import onnx
    model = load_checkpoint(args.ckpt, torch.device("cpu"), lsh_seed=args.lsh_seed)
    # a synthetic event fixes nothing but the column layout: the hit count is a dynamic axis
    g = torch.Generator().manual_seed(0)
    cols = torch.randn(1000, len(FEAT_COLS), generator=g)
    cols[:, FEAT_COLS.index("thit_role")] = torch.randint(0, NROLE, (1000,), generator=g).float()
    cols[:, FEAT_COLS.index("thit_modality")] = 0.0
    rule = [torch.from_numpy(a) for a in rule_args(0.5, None)]
    nhits = torch.export.Dim("nhits", min=2, max=10**6)
    torch.onnx.export(Deployed(model).eval(), (cols, *rule), args.out, dynamo=True,
                      input_names=INPUTS, output_names=["slot"], external_data=False,
                      dynamic_shapes=({0: nhits}, None, None, None, None), optimize=True)
    m = onnx.load(args.out)
    onnx.checker.check_model(m)
    here = os.path.dirname(os.path.abspath(__file__))
    git = subprocess.run(["git", "-C", here, "describe", "--always", "--dirty"],
                         capture_output=True, text=True).stdout.strip()
    with open(args.ckpt, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    # the checkpoint as run/epoch (the names of docs/results.md); its SHA-256 identifies it exactly
    run_epoch = "/".join(os.path.abspath(args.ckpt).split(os.sep)[-2:])
    meta = dict(checkpoint=run_epoch, checkpoint_sha256=sha, attn=model.attn,
                lsh_seed=str(args.lsh_seed) if model.attn == "lsh" else "", slots=str(len(model.slots)),
                columns=",".join(FEAT_COLS), output="slot id per hit, -1 = background",
                code=git, torch=torch.__version__)
    for key, v in meta.items():
        m.metadata_props.add(key=key, value=v)
    onnx.save(m, args.out)
    print(f"{args.out}: {os.path.getsize(args.out) / 1e6:.1f} MB, {model.attn} attention, "
          f"checkpoint sha256 {sha[:12]}, code {git}")


def margin(P0, pa, lab_t, lab_o, rule):
    """for an event with differing hits: the smallest distance of a PyTorch probability that the
    rule compares to the threshold it is compared with, over the slots that either runtime gives
    a differing hit (their activities; their probabilities for the differing hits, and the gaps
    between them). One slot whose activity crosses the threshold moves hits that are not its
    own, so the slots of all differing hits of the event are taken together."""
    thr, k, p_hi, floor = (float(a) for a in rule)
    h = np.flatnonzero(lab_t != lab_o)
    s = np.unique(np.concatenate([lab_t[h], lab_o[h]]))
    s = s[s >= 0]
    p = P0[np.ix_(s, h)]
    d = [np.abs(pa[s] - thr), np.abs(p - thr).ravel()]
    if np.isfinite(k):
        d += [np.abs(pa[s] - floor), np.abs(p - p_hi).ravel()]
    if len(s) > 1:
        d.append(np.diff(np.sort(p, 0), axis=0).ravel())        # which slot is the best
    return float(np.concatenate(d).min())


def check(args):
    import onnxruntime as ort
    import matplotlib
    import matplotlib.ticker
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plotting import style

    torch.set_num_threads(1)
    model = load_checkpoint(args.ckpt, torch.device("cpu"), lsh_seed=args.lsh_seed)
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
    meta = sess.get_modelmeta().custom_metadata_map
    assert meta.get("columns") == ",".join(FEAT_COLS), "the graph expects other columns than data.FEAT_COLS"
    rescue = parse_rescue(args.rescue)
    rule = rule_args(args.thr, rescue)
    os.makedirs(args.outdir, exist_ok=True)

    lines = [f"onnx {args.onnx} (attn {meta.get('attn')}, code {meta.get('code')}), checkpoint {args.ckpt}",
             f"rule thr {args.thr}, rescue {args.rescue or 'off'}; one CPU thread; times per event",
             f"{'input':28s} {'events':>6s} {'hits':>9s} {'diff hits':>9s} {'diff ev':>7s} "
             f"{'max margin':>10s} {'ORT ms':>7s} {'torch ms':>8s}"]
    fig, ax = plt.subplots(figsize=(5, 4))
    for i, fp in enumerate(args.inputs):
        t = pq.read_table(fp, columns=FEAT_COLS)
        det = (t.schema.metadata or {}).get(b"detector", b"?").decode()
        sample = os.path.basename(os.path.dirname(os.path.abspath(fp)))
        name = f"{sample}/{os.path.basename(fp)}"
        nh, t_ort, t_torch, ndiff, nev_diff, marg, nev = [], [], [], 0, 0, [], 0
        for j in range(t.num_rows):
            if nev == args.events:
                break
            c = {f: np.asarray(t.column(f)[j].as_py()) for f in FEAT_COLS}
            if len(c["thit_x"]) < 2:
                continue
            nev += 1
            t0 = time.perf_counter()
            x, etaphi = featurize(c)                       # genfit/export_infer.py, step A
            X, E = torch.from_numpy(x), torch.from_numpy(etaphi)
            lab_t = model.assign(X, E, args.thr, rescue)
            t1 = time.perf_counter()
            cols = np.stack([np.asarray(c[f], np.float32) for f in FEAT_COLS], 1)
            lab_o = sess.run(None, dict(zip(INPUTS, [cols] + rule)))[0]
            t2 = time.perf_counter()
            nh.append(len(cols)); t_torch.append(1e3 * (t1 - t0)); t_ort.append(1e3 * (t2 - t1))
            if (lab_t != lab_o).any():
                with torch.no_grad():
                    act, A, _, _ = model(X, E)
                marg.append(margin(torch.sigmoid(A).numpy(), torch.sigmoid(act).numpy(), lab_t, lab_o, rule))
                ndiff += int((lab_t != lab_o).sum()); nev_diff += 1
        mm = f"{max(marg):.1e}" if marg else "-"
        lines.append(f"{name:28s} {nev:6d} {sum(nh):9d} {ndiff:9d} {nev_diff:7d} {mm:>10s} "
                     f"{np.mean(t_ort):7.1f} {np.mean(t_torch):8.1f}")
        col, mk = style(i)
        ax.plot(nh, t_ort, mk[0], color=col, ms=3, ls="", label=f"{sample} ({det}), ONNX Runtime")
        ax.plot(nh, t_torch, mk[0], color=col, ms=3, ls="", mfc="none", alpha=0.5, label=f"{sample} ({det}), PyTorch")
    ax.set_xlabel("tracker hits per event"); ax.set_ylabel("time per event, one CPU thread [ms]")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.legend(fontsize="x-small", frameon=False)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.tight_layout(); fig.savefig(os.path.join(args.outdir, "onnx_time.pdf")); plt.close(fig)
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(args.outdir, "onnx_check.txt"), "w") as f:
        f.write(txt + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="checkpoint -> one self-contained .onnx file")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--lsh-seed", type=int, default=0, help="block attention: the projections (load_checkpoint)")
    c = sub.add_parser("check", help="ONNX Runtime against PyTorch on canonical chunks, hit by hit, and timing")
    c.add_argument("--onnx", required=True)
    c.add_argument("--ckpt", required=True)
    c.add_argument("--lsh-seed", type=int, default=0)
    c.add_argument("--inputs", nargs="+", required=True, help="canonical parquet chunks, one row per input")
    c.add_argument("--events", type=int, default=200, help="events per input")
    c.add_argument("--thr", type=float, default=0.5)
    c.add_argument("--rescue", default="", metavar="K,P_HI,FLOOR")
    c.add_argument("--outdir", required=True)
    args = ap.parse_args()
    export(args) if args.cmd == "export" else check(args)


if __name__ == "__main__":
    main()
