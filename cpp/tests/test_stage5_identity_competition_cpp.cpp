#include "radar/tracker.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#define S51_CHECK(cond)                                                                      \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      std::cerr << "CHECK FAILED at line " << __LINE__ << ": " #cond "\n";                   \
      std::exit(1);                                                                          \
    }                                                                                        \
  } while (0)

namespace {

using namespace radar;

std::vector<std::string> roster() {
  return {"R1", "R3", "R4", "R7", "B1", "B3", "B4", "B7"};
}

VehicleTrack make_confirmed_track(int tid, float x1, float y1, float x2, float y2, double t) {
  VehicleTrack tr;
  tr.track_id = tid;
  tr.filter = BoxKalman(Box{x1, y1, x2, y2}, t);
  tr.state = TrackState::CONFIRMED;
  tr.hits = 4;
  tr.observed = true;
  tr.last_detection_box = Box{x1, y1, x2, y2};
  tr.world_measurement = Point2d{tid == 1 ? 820.0 : 1200.0, 500.0};
  return tr;
}

void add_ev(IdentityManager& mgr, int tid, const std::string& label, double conf, int frame_idx) {
  ArmorEvidence ev;
  ev.track_id = tid;
  ev.label = label;
  ev.confidence = conf;
  ev.color_committed = true;
  ev.light_color = label.empty() ? '\0' : label[0];
  mgr.add_evidence(ev, frame_idx);
}

IdentityOptions opts_i0() {
  return IdentityOptions{};
}

IdentityOptions opts_c1() {
  IdentityOptions o;
  o.filter_unconfirmable_before_assign = true;
  return o;
}

IdentityOptions opts_c2(double prior = 0.8) {
  IdentityOptions o;
  o.evidence_strength_prior = prior;
  o.min_label_evidence_frames = 2;
  return o;
}

IdentityOptions opts_c3(double prior = 0.8) {
  IdentityOptions o;
  o.filter_unconfirmable_before_assign = true;
  o.evidence_strength_prior = prior;
  o.min_label_evidence_frames = 2;
  return o;
}

void check_red_freeze_sequence(const IdentityOptions& opts,
                               bool swap_ids,
                               int end_frame,
                               std::string& out_weak_final,
                               std::string& out_strong_final,
                               std::string& out_weak_prop,
                               std::string& out_strong_prop,
                               std::string& out_weak_rej,
                               std::string& out_strong_rej) {
  IdentityManager mgr(roster(), 0.85, 0.55, 0.12, 2, 5, opts);
  const int weak_id = swap_ids ? 2 : 1;
  const int strong_id = swap_ids ? 1 : 2;
  VehicleTrack t_weak = make_confirmed_track(weak_id, 411.4f, 638.7f, 520.0f, 738.9f, 0.0);
  VehicleTrack t_strong = make_confirmed_track(strong_id, 1125.1f, 627.0f, 1276.1f, 745.0f, 0.0);
  std::vector<VehicleTrack*> tracks = {&t_weak, &t_strong};
  std::map<int, Point2d> wpos = {{weak_id, {820.0, 500.0}}, {strong_id, {1200.0, 500.0}}};
  std::map<int, char> cols = {{weak_id, 'R'}, {strong_id, 'R'}};

  std::map<int, IdentityAssignDebug> dbg;
  std::map<std::string, VehicleTrack*> out;
  for (int f = 3; f <= end_frame; ++f) {
    double ts = f * 0.2;
    std::vector<int> decay_ids;
    if (f <= 5) {
      decay_ids = {weak_id, strong_id};
    } else {
      // Mirrors refresh_skip on weak track once confirmed in I0
      decay_ids = mgr.has_confirmed_identity(weak_id) ? std::vector<int>{strong_id} : std::vector<int>{weak_id, strong_id};
    }
    mgr.begin_frame(decay_ids, f);
    if (f <= 5 || !mgr.has_confirmed_identity(weak_id)) {
      add_ev(mgr, weak_id, "R1", 0.2332, f);
    }
    add_ev(mgr, strong_id, "R1", 0.8764, f);
    add_ev(mgr, strong_id, "R3", 0.4087, f);
    out = mgr.assign(tracks, wpos, &dbg, &cols, ts);
  }
  out_weak_final.clear();
  out_strong_final.clear();
  for (const auto& [name, tr] : out) {
    if (tr->track_id == weak_id) out_weak_final = name;
    if (tr->track_id == strong_id) out_strong_final = name;
  }
  out_weak_prop = dbg[weak_id].proposed_label;
  out_strong_prop = dbg[strong_id].proposed_label;
  out_weak_rej = dbg[weak_id].reject_reason;
  out_strong_rej = dbg[strong_id].reject_reason;
}

void test_01_red_freeze_repro_and_fix() {
  std::string wf, sf, wp, sp, wr, sr;
  // I0 baseline MUST reproduce the bug: weak track steals R1, strong track proposed R3 and rejected low_confidence
  check_red_freeze_sequence(opts_i0(), false, 6, wf, sf, wp, sp, wr, sr);
  std::cout << "[I0] weak_prop=" << wp << " weak_final=" << wf << " weak_rej=" << wr
            << " | strong_prop=" << sp << " strong_final=" << sf << " strong_rej=" << sr << "\n";
  S51_CHECK(wf == "R1");
  S51_CHECK(sf.empty());
  S51_CHECK(sp == "R3");
  S51_CHECK(sr == "low_confidence");

  // C1 alone (prior=0): stops strong track from being mis-proposed R3, but weak (prob=1.0) still beats strong (prob=0.682) on R1!
  check_red_freeze_sequence(opts_c1(), false, 6, wf, sf, wp, sp, wr, sr);
  std::cout << "[C1] weak_prop=" << wp << " weak_final=" << wf << " weak_rej=" << wr
            << " | strong_prop=" << sp << " strong_final=" << sf << " strong_rej=" << sr << "\n";
  S51_CHECK(sp.empty());
  S51_CHECK(wf == "R1");
  S51_CHECK(sf.empty());

  // C2 alone (prior=0.5, f=3..6): blocks weak from confirming R1, yet Hungarian STILL pairs (weak->R1, strong->R3) without C1!
  check_red_freeze_sequence(opts_c2(0.5), false, 6, wf, sf, wp, sp, wr, sr);
  std::cout << "[C2 p=0.5 f=3..6] weak_prop=" << wp << " weak_final=" << wf << " weak_rej=" << wr
            << " | strong_prop=" << sp << " strong_final=" << sf << " strong_rej=" << sr << "\n";
  S51_CHECK(wf.empty());
  S51_CHECK(sf.empty());
  S51_CHECK(wp == "R1");
  S51_CHECK(sp == "R3");

  // C3 combined (prior=0.5, f=3..6): BOTH C1 and C2 are required -> strong wins & confirms R1, weak unmatched!
  check_red_freeze_sequence(opts_c3(0.5), false, 6, wf, sf, wp, sp, wr, sr);
  std::cout << "[C3 p=0.5 f=3..6] weak_prop=" << wp << " weak_final=" << wf << " weak_rej=" << wr
            << " | strong_prop=" << sp << " strong_final=" << sf << " strong_rej=" << sr << "\n";
  S51_CHECK(sf == "R1");
  S51_CHECK(wf.empty());

  // C2 with prior=0.8 over frames 3..7: print & verify exact behavior (note strong may confirm once weak no longer blocks or Hungarian may still pair weak->R1, strong->R3)
  check_red_freeze_sequence(opts_c2(0.8), false, 7, wf, sf, wp, sp, wr, sr);
  std::cout << "[C2 p=0.8 f=3..7] weak_prop=" << wp << " weak_final=" << wf << " weak_rej=" << wr
            << " | strong_prop=" << sp << " strong_final=" << sf << " strong_rej=" << sr << "\n";
  S51_CHECK(wf.empty());
  S51_CHECK(sf.empty() || sf == "R1");
  check_red_freeze_sequence(opts_c3(0.8), false, 7, wf, sf, wp, sp, wr, sr);
  S51_CHECK(sf == "R1");
  S51_CHECK(wf.empty());
}

void test_02_swapped_track_order() {
  std::string wf, sf, wp, sp, wr, sr;
  check_red_freeze_sequence(opts_c3(0.5), true, 6, wf, sf, wp, sp, wr, sr);
  S51_CHECK(sf == "R1");
  S51_CHECK(wf.empty());
  check_red_freeze_sequence(opts_c3(0.8), true, 7, wf, sf, wp, sp, wr, sr);
  S51_CHECK(sf == "R1");
  S51_CHECK(wf.empty());
}

void test_03_same_class_different_strength() {
  IdentityManager mgr(roster(), 0.85, 0.55, 0.12, 2, 5, opts_c3(0.8));
  VehicleTrack t1 = make_confirmed_track(1, 10, 10, 50, 50, 0.0);
  VehicleTrack t2 = make_confirmed_track(2, 200, 10, 260, 70, 0.0);
  std::vector<VehicleTrack*> tracks = {&t1, &t2};
  std::map<int, Point2d> wpos = {{1, {500, 500}}, {2, {1200, 500}}};
  std::map<int, char> cols = {{1, 'R'}, {2, 'R'}};
  std::map<std::string, VehicleTrack*> out;
  for (int f = 1; f <= 3; ++f) {
    mgr.begin_frame({1, 2}, f);
    add_ev(mgr, 1, "R1", 0.25, f);
    add_ev(mgr, 2, "R1", 0.88, f);
    out = mgr.assign(tracks, wpos, nullptr, &cols, f * 0.2);
  }
  S51_CHECK(out.count("R1") == 1 && out["R1"]->track_id == 2);
}

void test_04_two_simultaneously_weak() {
  IdentityManager mgr(roster(), 0.85, 0.55, 0.12, 2, 5, opts_c3(0.8));
  VehicleTrack t1 = make_confirmed_track(1, 10, 10, 50, 50, 0.0);
  VehicleTrack t2 = make_confirmed_track(2, 200, 10, 260, 70, 0.0);
  std::vector<VehicleTrack*> tracks = {&t1, &t2};
  std::map<int, Point2d> wpos = {{1, {500, 500}}, {2, {1200, 500}}};
  std::map<int, char> cols = {{1, 'R'}, {2, 'R'}};
  std::map<std::string, VehicleTrack*> out;
  for (int f = 1; f <= 3; ++f) {
    mgr.begin_frame({1, 2}, f);
    add_ev(mgr, 1, "R1", 0.22, f);
    add_ev(mgr, 2, "R1", 0.22, f);
    out = mgr.assign(tracks, wpos, nullptr, &cols, f * 0.2);
  }
  S51_CHECK(out.empty());
}

void test_05_single_weak_target() {
  IdentityManager mgr(roster(), 0.85, 0.55, 0.12, 2, 5, opts_c3(0.8));
  VehicleTrack t1 = make_confirmed_track(1, 10, 10, 50, 50, 0.0);
  std::vector<VehicleTrack*> tracks = {&t1};
  std::map<int, Point2d> wpos = {{1, {500, 500}}};
  std::map<int, char> cols = {{1, 'R'}};
  std::map<std::string, VehicleTrack*> out;
  for (int f = 1; f <= 2; ++f) {
    mgr.begin_frame({1}, f);
    add_ev(mgr, 1, "R1", 0.23, f);
    out = mgr.assign(tracks, wpos, nullptr, &cols, f * 0.2);
  }
  // raw total = 0.23*0.85 + 0.23 = 0.4255; eff prob = 0.4255 / (0.4255+0.8) = 0.347 < 0.55
  S51_CHECK(out.empty());
}

void test_06_multi_box_same_frame_counts_once() {
  IdentityManager mgr(roster(), 0.85, 0.55, 0.12, 1, 5, opts_c3(0.5));
  VehicleTrack t1 = make_confirmed_track(1, 10, 10, 50, 50, 0.0);
  std::vector<VehicleTrack*> tracks = {&t1};
  std::map<int, Point2d> wpos = {{1, {500, 500}}};
  std::map<int, char> cols = {{1, 'R'}};
  // Two boxes for R1 in the SAME frame_idx=1 must only count as 1 evidence frame (min_label_evidence_frames=2 blocks!)
  mgr.begin_frame({1}, 1);
  add_ev(mgr, 1, "R1", 0.90, 1);
  add_ev(mgr, 1, "R1", 0.85, 1);
  auto out1 = mgr.assign(tracks, wpos, nullptr, &cols, 0.2);
  S51_CHECK(out1.empty());
  // Frame 2 supplies 2nd independent frame -> now confirms cleanly!
  mgr.begin_frame({1}, 2);
  add_ev(mgr, 1, "R1", 0.85, 2);
  auto out2 = mgr.assign(tracks, wpos, nullptr, &cols, 0.4);
  S51_CHECK(out2.count("R1") == 1 && out2["R1"]->track_id == 1);
}

void test_07_confirmed_disappear_and_reappear() {
  IdentityManager mgr(roster(), 0.85, 0.55, 0.12, 2, 5, opts_c3(0.8));
  VehicleTrack t1 = make_confirmed_track(1, 10, 10, 50, 50, 0.0);
  std::map<int, Point2d> wpos = {{1, {500, 500}}};
  std::map<int, char> cols = {{1, 'R'}};
  for (int f = 1; f <= 3; ++f) {
    mgr.begin_frame({1}, f);
    add_ev(mgr, 1, "R1", 0.90, f);
    mgr.assign({&t1}, wpos, nullptr, &cols, f * 0.2);
  }
  S51_CHECK(mgr.has_confirmed_identity(1) && mgr.confirmed_label(1) == "R1");
  // Disappear for 5 frames
  for (int f = 4; f <= 8; ++f) {
    mgr.begin_frame({}, f);
    auto out = mgr.assign({}, {}, nullptr, nullptr, f * 0.2);
    S51_CHECK(out.empty());
  }
  // Reappear with fresh strong R1 evidence on a new track T9
  VehicleTrack t9 = make_confirmed_track(9, 12, 12, 52, 52, 2.0);
  std::map<int, Point2d> wpos9 = {{9, {510, 505}}};
  std::map<int, char> cols9 = {{9, 'R'}};
  std::map<std::string, VehicleTrack*> out;
  for (int f = 9; f <= 11; ++f) {
    mgr.begin_frame({9}, f);
    add_ev(mgr, 9, "R1", 0.90, f);
    out = mgr.assign({&t9}, wpos9, nullptr, &cols9, f * 0.2);
  }
  S51_CHECK(out.count("R1") == 1 && out["R1"]->track_id == 9);
}

void test_depth_crossing() {
  VehicleTracker tracker(.18, .08, 1, 3.);
  const Box a{10, 0, 90, 70}, b{30, 0, 110, 70};
  auto before = tracker.update({{a, .9f, 0, 'R', Point2d{800, 400}},
                                {b, .9f, 1, 'R', Point2d{1150, 400}}}, 0.);
  S51_CHECK(before.size() == 2);
  const int id = before.front()->track_id;
  auto after = tracker.update({{a, .9f, 0, 'R', Point2d{1160, 410}},
                               {b, .9f, 1, 'R', Point2d{790, 400}}}, .2);
  S51_CHECK(after.size() == 2);
  S51_CHECK(after[0]->track_id == id && after[0]->plate_request == 1);
  S51_CHECK(after[1]->plate_request == 0);
  tracker.update({}, .3);
  // A plausible displacement after a gap is allowed.
  auto recovered = tracker.update({{b, .9f, 0, 'R', Point2d{940, 400}}}, .8);
  S51_CHECK(recovered[0]->observed && recovered[0]->track_id == id);
}

void test_plate_team_crossing() {
  // The two detections have exchanged x positions. They remain close enough
  // for either geometric association. ROI indices are deliberately reordered.
  VehicleTracker tracker(0.18, 0.08, 1, 3.0);
  const Box left{0, 0, 80, 70};
  const Box right{42, 0, 122, 70};
  auto initial = tracker.update({{left, .95f, 0, 'R'}, {right, .95f, 1, 'B'}}, 0.0);
  S51_CHECK(initial.size() == 2);
  int red = initial.front()->track_id;
  auto crossed = tracker.update({{left, .96f, 0, 'B'}, {right, .95f, 1, 'R'}}, 0.2);
  S51_CHECK(crossed.size() == 2);
  S51_CHECK(crossed[0]->track_id == red && crossed[0]->plate_request == 1);
  S51_CHECK(crossed[0]->measurement_box().x1 == right.x1);
  S51_CHECK(crossed[1]->plate_request == 0);
  auto missed = tracker.update({}, 0.3);
  for (auto* tr : missed) S51_CHECK(!tr->observed && tr->plate_request == -1);

  // No team signal on a low confidence observation. Geometry may recover
  // the track, and the old ROI index must not leak into this frame.
  auto recovered = tracker.update({{right, .14f, 0, 0}}, 0.4);
  S51_CHECK(recovered.size() == 2);
  int observed = 0;
  for (auto* tr : recovered) {
    if (tr->observed) {
      S51_CHECK(tr->plate_request == 0 && tr->plate_team != 0);
      ++observed;
    }
  }
  S51_CHECK(observed == 1);
}

}  // namespace

int main(int argc, char** argv) {
  std::string name = (argc > 1) ? argv[1] : "all";
  if (name == "all" || name == "s51_01_red_freeze_repro_and_fix") test_01_red_freeze_repro_and_fix();
  if (name == "all" || name == "s51_02_swapped_track_order") test_02_swapped_track_order();
  if (name == "all" || name == "s51_03_same_class_different_strength") test_03_same_class_different_strength();
  if (name == "all" || name == "s51_04_two_simultaneously_weak") test_04_two_simultaneously_weak();
  if (name == "all" || name == "s51_05_single_weak_target") test_05_single_weak_target();
  if (name == "all" || name == "s51_06_multi_box_same_frame_counts_once") test_06_multi_box_same_frame_counts_once();
  if (name == "all" || name == "s51_07_confirmed_disappear_and_reappear") test_07_confirmed_disappear_and_reappear();
  if (name == "all" || name == "depth_crossing") test_depth_crossing();
  if (name == "all" || name == "plate_team_crossing") test_plate_team_crossing();
  std::cout << "OK (" << name << ")\n";
  return 0;
}
