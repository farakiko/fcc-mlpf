/*
 * TrackFormerTrackFinder: the [T] track finder of fcc-mlpf (pipeline/pretrain/tracking/) as a
 * Gaudi algorithm.
 *
 * The model runs as one ONNX graph written by pipeline/pretrain/tracking/export_onnx.py, which
 * contains the feature definition, the network and the decision rule. The graph takes the
 * canonical hit columns of one event (cols[N, 21], data.FEAT_COLS) and the thresholds of the
 * rule, and returns a track-slot id per hit (-1 = background). This algorithm therefore does
 * what the detector's postprocessing adapter does in Python: it lists the hits of the input
 * collections in order, fills their columns, and groups the hits by slot into tracks, as step B
 * of the Genfit chain does (genfit/write_mltracks.py).
 *
 *  input:   planar tracker hits, several collections, each with its canonical role
 *           (edm4hep::TrackerHitPlaneCollection; PlanarRoles in the same order)
 *  output:  edm4hep::TrackCollection: hits only, no track state (to be fitted by Genfit);
 *           one track per slot with at least MinHits hits, in increasing slot order, its hits
 *           in input order
 *
 * Drift-chamber hits (edm4hep::SenseWireHit, IDEA) are not supported yet: their columns (drift
 * distance, left and right candidate points) must reproduce the IDEA adapter first.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "onnxruntime_cxx_api.h"

#include "Gaudi/Property.h"
#include "GaudiKernel/GaudiException.h"

#include "k4FWCore/Transformer.h"

#include "edm4hep/TrackCollection.h"
#include "edm4hep/TrackerHitPlaneCollection.h"

namespace {

// data.FEAT_COLS: the column layout the graph expects; checked against its "columns" metadata
const std::vector<std::string> kColumns = {
    "thit_x",           "thit_y",          "thit_z",           "thit_role",          "thit_modality",
    "thit_edep",        "thit_du",         "thit_dv",          "thit_dw",            "thit_drift",
    "thit_drift_err",   "thit_alongwire_err", "thit_wire_stereo", "thit_wire_azim",  "thit_left_x",
    "thit_left_y",      "thit_left_z",     "thit_right_x",     "thit_right_y",       "thit_right_z",
    "thit_nclusters"};
constexpr std::size_t kNcol = 21;

// export_onnx.py: graph inputs and output
const std::vector<std::string> kInputs = {"cols", "thr", "k", "p_hi", "floor"};
const std::string kOutput = "slot";

} // namespace

struct TrackFormerTrackFinder final
    : k4FWCore::Transformer<edm4hep::TrackCollection(const std::vector<const edm4hep::TrackerHitPlaneCollection*>&)> {

  TrackFormerTrackFinder(const std::string& name, ISvcLocator* svcLoc)
      : Transformer(name, svcLoc, {KeyValues("InputPlanarHitCollections", {"InputPlanarHitCollections"})},
                    {KeyValues("OutputTracks", {"MLTracks"})}) {}

  StatusCode initialize() override {
    if (const auto sc = Transformer::initialize(); sc.isFailure()) {
      return sc;
    }
    if (!m_rescue.value().empty() && m_rescue.value().size() != 3) {
      error() << "Rescue takes three values (K, P_HI, FLOOR) or none" << endmsg;
      return StatusCode::FAILURE;
    }
    m_env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, name().c_str());
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(m_threads);
    options.SetInterOpNumThreads(1);
    m_session = std::make_unique<Ort::Session>(*m_env, m_modelPath.value().c_str(), options);

    // the graph must be one export_onnx.py wrote, for this column layout
    Ort::AllocatorWithDefaultOptions alloc;
    std::vector<std::string> inputs, outputs;
    for (std::size_t i = 0; i < m_session->GetInputCount(); ++i) {
      inputs.emplace_back(m_session->GetInputNameAllocated(i, alloc).get());
    }
    for (std::size_t i = 0; i < m_session->GetOutputCount(); ++i) {
      outputs.emplace_back(m_session->GetOutputNameAllocated(i, alloc).get());
    }
    if (inputs != kInputs || outputs != std::vector<std::string>{kOutput}) {
      error() << m_modelPath.value() << " does not have the inputs and output of export_onnx.py" << endmsg;
      return StatusCode::FAILURE;
    }
    const auto meta = m_session->GetModelMetadata();
    const auto lookup = [&](const char* key) {
      const auto v = meta.LookupCustomMetadataMapAllocated(key, alloc);
      return v ? std::string(v.get()) : std::string();
    };
    std::vector<std::string> columns;
    std::stringstream ss(lookup("columns"));
    for (std::string c; std::getline(ss, c, ',');) {
      columns.push_back(c);
    }
    if (columns != kColumns) {
      error() << m_modelPath.value() << " expects the columns [" << lookup("columns")
              << "], this algorithm fills another layout" << endmsg;
      return StatusCode::FAILURE;
    }
    const bool rescue = !m_rescue.value().empty();
    m_rule = {static_cast<float>(m_threshold.value()),
              rescue ? static_cast<float>(m_rescue.value()[0]) : std::numeric_limits<float>::infinity(),
              rescue ? static_cast<float>(m_rescue.value()[1]) : 1.f,
              rescue ? static_cast<float>(m_rescue.value()[2]) : 1.f};
    info() << "model " << m_modelPath.value() << " (" << lookup("attn") << " attention, checkpoint "
           << lookup("checkpoint") << ", sha256 " << lookup("checkpoint_sha256").substr(0, 12) << ", code "
           << lookup("code") << "); threshold " << m_threshold.value() << ", rescue "
           << (rescue ? "on" : "off") << endmsg;
    return StatusCode::SUCCESS;
  }

  edm4hep::TrackCollection
  operator()(const std::vector<const edm4hep::TrackerHitPlaneCollection*>& planar) const override {
    const auto t0 = std::chrono::steady_clock::now();
    if (planar.size() != m_roles.value().size()) {
      throw GaudiException("PlanarRoles must give one role per input collection", name(), StatusCode::FAILURE);
    }
    // the hit rows: the collections in order, each in its own order (detectors.py, "collection")
    std::vector<edm4hep::TrackerHitPlane> hits;
    std::vector<float> cols;
    for (std::size_t c = 0; c < planar.size(); ++c) {
      for (const auto& hit : *planar[c]) {
        std::array<float, kNcol> row{};                   // every wire column stays 0
        row[0] = static_cast<float>(hit.getPosition().x);
        row[1] = static_cast<float>(hit.getPosition().y);
        row[2] = static_cast<float>(hit.getPosition().z);
        row[3] = static_cast<float>(m_roles.value()[c]);
        row[4] = 0.f;                                      // modality: planar
        row[5] = hit.getEDep();
        row[6] = hit.getDu();
        row[7] = hit.getDv();
        cols.insert(cols.end(), row.begin(), row.end());
        hits.push_back(hit);
      }
    }
    edm4hep::TrackCollection tracks;
    const auto n = static_cast<int64_t>(hits.size());
    if (n == 0) {
      return tracks;
    }
    if (n > m_maxHits) {
      m_skipped++;
      warning() << "event with " << n << " hits > MaxHits = " << m_maxHits << ": no tracks" << endmsg;
      return tracks;
    }

    const auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const std::array<int64_t, 2> shape{n, static_cast<int64_t>(kNcol)};
    auto rule = m_rule;
    std::vector<Ort::Value> in;
    in.push_back(Ort::Value::CreateTensor<float>(mem, cols.data(), cols.size(), shape.data(), shape.size()));
    for (auto& v : rule) {
      in.push_back(Ort::Value::CreateTensor<float>(mem, &v, 1, nullptr, 0));
    }
    std::vector<const char*> inNames;
    for (const auto& s : kInputs) {
      inNames.push_back(s.c_str());
    }
    const char* outName = kOutput.c_str();
    auto out = m_session->Run(Ort::RunOptions{nullptr}, inNames.data(), in.data(), in.size(), &outName, 1);
    const int64_t* slot = out.front().GetTensorData<int64_t>();

    std::map<int64_t, std::vector<int64_t>> rows;         // slot -> rows, slots in increasing order
    for (int64_t j = 0; j < n; ++j) {
      if (slot[j] >= 0) {
        rows[slot[j]].push_back(j);
      }
    }
    for (const auto& [s, r] : rows) {
      if (static_cast<int>(r.size()) < m_minHits) {
        continue;
      }
      auto track = tracks.create();
      for (const auto j : r) {
        track.addToTrackerHits(hits[j]);
      }
    }
    m_events++;
    m_nTracks += tracks.size();
    m_nHits += n;
    m_microseconds += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    return tracks;
  }

  StatusCode finalize() override {
    const long events = m_events.load();
    const double ev = std::max(events, 1L);
    info() << events << " events with hits run through the model, " << m_skipped.load()
           << " skipped (MaxHits); per event: " << m_nHits.load() / ev << " hits, " << m_nTracks.load() / ev
           << " tracks, " << 1e-3 * m_microseconds.load() / ev << " ms (columns, model, tracks; wall clock)" << endmsg;
    return Transformer::finalize();
  }

private:
  Gaudi::Property<std::string> m_modelPath{this, "ModelPath", "", "ONNX graph written by export_onnx.py"};
  Gaudi::Property<std::vector<int>> m_roles{
      this, "PlanarRoles", {}, "canonical role of each input collection (detectors.py), in the same order"};
  Gaudi::Property<double> m_threshold{this, "Threshold", 0.5, "slot activity and hit probability threshold"};
  Gaudi::Property<std::vector<double>> m_rescue{
      this, "Rescue", {}, "slot acceptance on hit evidence (K, P_HI, FLOOR), empty = off (TrackFormer.assign)"};
  Gaudi::Property<int> m_minHits{this, "MinHits", 3, "fewest hits of a track (write_mltracks.py --min-hits)"};
  Gaudi::Property<int> m_maxHits{this, "MaxHits", 20000, "events with more hits are skipped (memory)"};
  Gaudi::Property<int> m_threads{this, "NumThreads", 1, "ONNX Runtime intra-op threads"};

  std::unique_ptr<Ort::Env> m_env;
  std::unique_ptr<Ort::Session> m_session;
  std::array<float, 4> m_rule{};                           // thr, k, p_hi, floor

  // run summary, printed by finalize()
  mutable std::atomic<long> m_events{0}, m_skipped{0}, m_nTracks{0}, m_nHits{0}, m_microseconds{0};
};

DECLARE_COMPONENT(TrackFormerTrackFinder)
