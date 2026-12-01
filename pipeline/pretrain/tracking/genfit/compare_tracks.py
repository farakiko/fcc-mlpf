"""
Two track collections of the same events, compared track by track as hit sets: the check that
two implementations of one finder agree, for example the [T] finder in Key4hep
(run_genfit.py --model, MLTracks_<name>) against steps A and B of the Python chain (MLTracks).
A track counts as identical if the other collection holds a track with exactly its hits; the
hits of the other tracks are counted too, and whether the identical tracks also come in the
same order with their hits in the same order (as both implementations write them).

  python compare_tracks.py --files 'work/*.edm4hep.root' --a MLTracks --b MLTracks_v2
"""
import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import edm4hep_io as io


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", required=True, help="EDM4hep files or globs holding both collections")
    ap.add_argument("--a", required=True, help="reference collection")
    ap.add_argument("--b", required=True, help="collection compared with it")
    args = ap.parse_args()
    files = sorted(f for g in args.files for f in glob.glob(g))
    if not files:
        sys.exit("no input files")
    nev = ntrk_a = ntrk_b = same = hits_a = hits_b = ev_diff = 0
    ordered = True
    for fp in files:
        ef = io.EventFile(fp)
        for i in range(ef.n):
            ta, tb = io.track_hits(ef, i, args.a), io.track_hits(ef, i, args.b)
            sa, sb = [frozenset(t) for t in ta], [frozenset(t) for t in tb]
            common = set(sa) & set(sb)
            nev += 1; ntrk_a += len(ta); ntrk_b += len(tb); same += len(common)
            hits_a += sum(len(t) for t in sa if t not in common)
            hits_b += sum(len(t) for t in sb if t not in common)
            ev_diff += len(common) < max(len(sa), len(sb))
            ordered &= [t for t in ta if frozenset(t) in common] == [t for t in tb if frozenset(t) in common]
    print(f"{len(files)} files, {nev} events: {args.a} {ntrk_a} tracks, {args.b} {ntrk_b} tracks, "
          f"{same} identical")
    print(f"  not identical: {ntrk_a - same} tracks ({hits_a} hits) in {args.a}, {ntrk_b - same} tracks "
          f"({hits_b} hits) in {args.b}, in {ev_diff} events")
    print(f"  identical tracks in the same order, hits in the same order: {'yes' if ordered else 'no'}")


if __name__ == "__main__":
    main()
