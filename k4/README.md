# k4 — the [T] track finder in Key4hep

This directory runs the [T] track finder of [`pipeline/pretrain/tracking/`](../pipeline/pretrain/tracking/README.md)
inside Key4hep, as a Gaudi algorithm that reads the digitized tracker hits of an event and
writes an `edm4hep::TrackCollection`. The tracks carry hits only; `GenfitTrackFitter` fits them
in the same job. In the Python chain the same result takes two steps in two environments: the
model in PyTorch (step A) and the conversion of its labels into tracks (step B, see
[`genfit/README.md`](../pipeline/pretrain/tracking/genfit/README.md)). Here both happen in one
algorithm, which holds the hit objects themselves, so the hit-provenance replay of step B is
not needed.

## Design

The model runs as one ONNX graph written by `pipeline/pretrain/tracking/export_onnx.py`. The
graph contains the feature definition, the network and the decision rule, and maps the 21
canonical hit columns of one event (`data.FEAT_COLS`) to a track-slot id per hit. The algorithm
does what the detector's postprocessing adapter does in Python: it lists the hits of its input
collections in order, fills their columns, runs the graph once per event, and writes one track
per slot with at least `MinHits` hits, in increasing slot order and with its hits in input
order, as step B does. A model retrained with other features or thresholds is a new file and
needs no change here. At initialization the algorithm compares the column layout recorded in
the graph's metadata with its own and refuses a graph that expects another layout.

The integration targets CLD: the algorithm is meant to join key4hep/k4RecTracker as an
optional track finder next to `GGTFTrackFinder`, and to be compared there with conformal
tracking. It reads planar hits (`edm4hep::TrackerHitPlane`), which are all of CLD's tracker
hits. Drift-chamber hits (`edm4hep::SenseWireHit`, IDEA) are not supported; IDEA remains
R&D in this repository.

| property | default | meaning |
|---|---|---|
| `InputPlanarHitCollections` | | the planar hit collections, in the order of `detectors.py` |
| `PlanarRoles` | | the canonical role of each collection, in the same order |
| `OutputTracks` | `MLTracks` | the track collection |
| `ModelPath` | | the graph of `export_onnx.py` |
| `Threshold` | 0.5 | the threshold of the decision rule (`model.TrackFormer.assign`) |
| `Rescue` | none | the slot acceptance on hit evidence, three values (K, P_HI, FLOOR); CLD uses 4, 0.95, 0.05 |
| `MinHits` | 3 | the fewest hits of a track, as `write_mltracks.py --min-hits` |
| `MaxHits` | 20000 | events with more hits are skipped, with a warning and a counter |
| `NumThreads` | 1 | ONNX Runtime threads |

`genfit/run_genfit.py --model NAME=FILE.onnx` configures the algorithm from `detectors.py`, so
that collections and roles stay in one place.

## Build and run

The package builds against a Key4hep environment, which provides Gaudi, k4FWCore, EDM4hep and
ONNX Runtime; we use the nightly pinned for the Genfit chain.

```bash
source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh --spack -r 2026-10-04
cmake -S k4 -B k4/build && cmake --build k4/build -j8
```

Gaudi's `run` script in the build directory sets up the environment for the new component:

```bash
# find only: MLTracks_v2 next to the input collections
k4/build/run k4run pipeline/pretrain/tracking/genfit/run_genfit.py --detector cld \
    --inputFile <rec.edm4hep.root> --outputFile found.edm4hep.root \
    --model v2=t_cld_all.onnx --rescue 4,0.95,0.05
# find and fit in one job
k4/build/run k4run pipeline/pretrain/tracking/genfit/run_genfit.py --detector cld \
    --inputFile <rec.edm4hep.root> --outputFile fitted.edm4hep.root \
    --model v2=t_cld_all.onnx --rescue 4,0.95,0.05 --inputTracks MLTracks_v2
```

`genfit/compare_tracks.py` compares the tracks of this algorithm with those of steps A and B
on the same events, track by track as hit sets.
