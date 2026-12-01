#
# Step C of the ML->Genfit chain: Genfit (DAF) track fitting -- the pipeline's production
# fitting step, for any detector configured in detectors.py.
#
# Refits ANY edm4hep::TrackCollection (classical or ML track finder output) with
# k4RecTracker's GenfitTrackFitter: Kalman/DAF fit with material effects and B field
# taken from the DD4hep detector description. The fitter classifies each track hit by its
# type (TrackerHitPlane -> planar measurement, SenseWireHit -> wire measurement); the only
# detector-specific settings are the geometry and, for a drift chamber, its DD4hep name.
#
# Requires a key4hep NIGHTLY (GenfitTrackFitter is newer than the 2026-04-08 stable):
#   source /cvmfs/sw-nightlies.hsf.org/key4hep/setup.sh --spack -r 2026-10-04
#   k4run run_genfit.py --detector cld --inputFile <rec_ml.edm4hep.root>[,<rec_ml2>,...] \
#         --inputTracks MLTracks --outputFile fitted.edm4hep.root [--nev 5]
#   several collections in one pass (one fitter instance each, one I/O pass for all):
#   k4run run_genfit.py --detector cld --inputFile <rec_ml> --outputFile fitted.edm4hep.root \
#         --inputTracks MLTracks_v1,MLTracks_v2,SiTracks_Refitted \
#         --outputTracks GenfitTracks_v1,GenfitTracks_v2,GenfitBaseTracks
#   the [T] finder in the same job (steps A and B in C++, k4/README.md), from the digitized hits:
#   k4/build/run k4run run_genfit.py --detector cld --inputFile <rec> --outputFile fitted.edm4hep.root \
#         --model v2=t_cld_all.onnx --rescue 4,0.95,0.05 --inputTracks MLTracks_v2
#   (without --inputTracks the job only finds: MLTracks_v2 is written, nothing is fitted)
#
# Commissioning input = the conformal tracker's collection (--inputTracks SiTracks_Refitted);
# the ML pipeline swaps in the exported ML track collection (same algorithm, finder-agnostic
# -- confirmed by A. De Vita, also run on IDEA, CLD and ALLEGRO). The output carries the
# full input event plus GenfitTracks (input hits kept): per k4RecTracker main (2026-10),
# one output track per input track in input order, a failed fit written with chi2 = ndf = -1.
# analyze_fitted.py does not rely on the ordering (it matches fits to candidates by hits).
#
import inspect
import os
import sys

from Gaudi.Configuration import INFO
from Configurables import AuditorSvc, ChronoAuditor, EventDataSvc
from k4FWCore.parseArgs import parser

# k4run executes this file without __file__; the code object still knows its path
HERE = os.path.dirname(os.path.abspath(inspect.getframeinfo(inspect.currentframe()).filename))
sys.path.insert(0, HERE)
import detectors

parser.add_argument("--detector", required=True, choices=sorted(detectors.DETECTORS))
parser.add_argument("--inputFile", required=True,
                    help="input file, or comma-separated list (one geometry init for all)")
parser.add_argument("--outputFile", default="genfit_fitted.edm4hep.root")
parser.add_argument("--inputTracks", default="",
                    help="input TrackCollection(s) to fit, comma-separated (e.g. MLTracks, or the "
                         "baseline: detectors.py baseline_tracks); none: no fit")
parser.add_argument("--outputTracks", default="GenfitTracks",
                    help="fitted TrackCollection name, or a comma-separated list parallel to "
                         "--inputTracks (change it to refit a file that already carries "
                         "GenfitTracks, e.g. the baseline after an ML chain)")
parser.add_argument("--model", action="append", default=[], metavar="NAME=FILE.onnx",
                    help="run the [T] finder (k4/, TrackFormerTrackFinder) on the graph of "
                         "export_onnx.py, writing MLTracks_NAME; repeatable")
parser.add_argument("--rescue", default="", metavar="K,P_HI,FLOOR",
                    help="--model: slot acceptance on hit evidence (model.TrackFormer.assign), "
                         "e.g. 4,0.95,0.05 (CLD)")
parser.add_argument("--nev", type=int, default=-1)
parser.add_argument("--geometry", default="",
                    help="compact XML (default: the detector's geometry entry in detectors.py)")
args = parser.parse_known_args()[0]
cfg = detectors.get(args.detector)

from k4FWCore import IOSvc
io_svc = IOSvc("IOSvc")
io_svc.Input = args.inputFile.split(",") if "," in args.inputFile else args.inputFile
io_svc.Output = args.outputFile

finders = []
if args.model:
    try:
        from Configurables import TrackFormerTrackFinder
    except ImportError:
        sys.exit("--model needs the k4/ components: build them and run through k4/build/run (k4/README.md)")
    if any(mode != "collection" for _, _, _, mode in cfg["hits"]):
        sys.exit(f"--model: the finder reads planar hit collections only, not yet {args.detector}")
    for spec in args.model:
        name, path = spec.split("=", 1)
        finders.append(TrackFormerTrackFinder(
            f"TrackFormerTrackFinder_{name}",
            InputPlanarHitCollections=[digi for _, digi, _, _ in cfg["hits"]],
            PlanarRoles=[role for role, _, _, _ in cfg["hits"]],
            OutputTracks=[f"MLTracks_{name}"],
            ModelPath=os.path.abspath(path),
            Rescue=[float(v) for v in args.rescue.split(",")] if args.rescue else [],
            OutputLevel=INFO,
        ))

from Configurables import GenfitTrackFitter
ins = args.inputTracks.split(",") if args.inputTracks else []
outs = args.outputTracks.split(",") if ins else []
if len(ins) != len(outs):
    sys.exit(f"--inputTracks has {len(ins)} collections, --outputTracks {len(outs)}")
if not ins and not finders:
    sys.exit("nothing to do: give --inputTracks and/or --model")
fitters = []
for inp, out in zip(ins, outs):
    fitter = GenfitTrackFitter(
        f"GenfitTrackFitter_{out}",
        InputTracks=[inp],
        OutputFittedTracks=[out],
        OutputFittedTracksWithFilteredHits=[out + "FilteredHits"],
        OutputFittedHits=[out + "Hits"],
        OutputLevel=INFO,
    )
    fitter.UseBrems = False
    # DAF annealing (defaults from k4RecTracker's reference steering)
    fitter.BetaInit = 100
    fitter.BetaFinal = 0.05
    fitter.BetaSteps = 15
    fitter.InitializationType = 1
    fitter.SkipTrackOrdering = False
    # NOTE: do NOT set ListOfTypesToSkip=[0] (as in the k4RecTracker reference steering): that
    # is a GGTF convention marking unmatched tracks with type=0 -- freshly created ML track
    # collections carry the default type 0 and would all be skipped.
    fitter.ListOfTypesToSkip = []
    fitter.FilterTrackHits = True
    if cfg["wire_tracker"]:
        fitter.WireTrackerName = cfg["wire_tracker"]
    fitters.append(fitter)

from Configurables import GeoSvc
geoservice = GeoSvc("GeoSvc")
geoservice.detectors = [args.geometry or detectors.geometry_path(cfg)]
geoservice.OutputLevel = INFO
geoservice.EnableGeant4Geo = False

from k4FWCore import ApplicationMgr
audsvc = AuditorSvc()
audsvc.Auditors = [ChronoAuditor()]
ApplicationMgr(
    TopAlg=finders + fitters,
    EvtSel="NONE",
    ExtSvc=[geoservice, EventDataSvc("EventDataSvc"), audsvc],
    StopOnSignal=True,
    EvtMax=args.nev,
    OutputLevel=INFO,
)
