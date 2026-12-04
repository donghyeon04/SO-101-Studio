"""결정 0090, arm-software-spec 11.3.6: 시연 목록 읽기·무시 원·실행기 연결·폭 면만 집기·놓기 yaw."""
import itertools
import math

import pytest
from test_task import run
from test_task_check import StubSource, UsSkills, cand, runner
from test_workbench_bin import parallel_cfg, rig

from so101_studio.arm.skills import JAW_HALF_MM, _rect_gap
from so101_studio.core.config import load_demo_objects, load_workspace
from so101_studio.core.types import DetectedObject, MotionResult, ToolPose
from so101_studio.perception.ultrasonic.demo_match import _chord, match_demo

DEMO = load_demo_objects()
OK = MotionResult("ok", 1.0, ToolPose(0, 0, 0, 0))


def test_demo_list_and_ignore_circles(tmp_path):
    assert [(o["id"], o["width_mm"], o["length_mm"], o["height_mm"]) for o in DEMO.objects] == [("A", 30, 100, 40), ("B", 50, 50, 40), ("C", 40, 80, 40)]
    assert DEMO.match == {"chord_tol_mm": 12, "ambiguous_mm": 3, "angle_step_deg": 5}
    zones = DEMO.ignore_zones(load_workspace().safety_margin_mm)
    assert [(x, y) for x, y, _ in zones] == [(360, 80), (305, 145), (375, 160)]
    assert [r for *_, r in zones] == pytest.approx([62.2, 45.4, 54.7], abs=0.1)  # A는 30×100(2026-12-04 사용자 결정), 11.3.6 표는 80 기준
    (tmp_path / "off.yaml").write_text("demo_objects: off\nobjects: []\n", encoding="utf-8")
    assert load_demo_objects(tmp_path / "off.yaml") is None and load_demo_objects(tmp_path / "none.yaml") is None


class DemoSkills(UsSkills):
    def __init__(self, place_status="ok", **kw):
        super().__init__(**kw)
        self.picks, self.places, self.place_status = [], [], place_status

    def pick(self, obj, place_targets=None, width_only=False):
        self.picks.append((obj, place_targets, width_only))
        return OK

    def place_at(self, x, y, yaw=None):
        self.places.append((x, y, yaw))
        return MotionResult(self.place_status, 1.0, ToolPose(0, 0, 0, 0))


def stub_match(monkeypatch, fn):
    monkeypatch.setattr("so101_studio.task.runner.match_demo", fn)


def test_match_picks_listed_size_and_places_at_the_slot_with_yaw(monkeypatch):
    seen_used = []
    stub_match(monkeypatch, lambda res, objs, used, **kw: seen_used.append(set(used)) or (None if "A" in used else ("A", 20.0)))
    src, sk = StubSource([[cand(1, 200, 190)], [cand(2, 200, 190)]]), DemoSkills()
    tr = runner(src, skills=sk, demo=DEMO)
    res, seen = run(tr)
    (obj, targets, width_only), = sk.picks
    assert (obj.id, obj.width_mm, obj.length_mm, obj.height_mm, obj.angle_deg, obj.x_mm, obj.y_mm) == ("A", 30, 100, 40, 20.0, 200, 190)
    assert targets == [(360, 80)] and width_only and sk.places == [(360, 80, 90)]
    assert res["picked"] == ["A"] and "place:right" not in sk.calls
    assert [e.detail["demo_id"] for e in seen if e.state == "CHECK" and e.result == "ok"][:2] == ["A", None]  # 두 번째는 이미 옮김: 건너뜀
    assert seen_used[:2] == [set(), {"A"}] and src.failures == [] and len(sk.picks) == 1
    assert res["end"] in ("no_objects", "no_demo_match")


def test_failed_place_does_not_use_the_object_and_used_resets_each_run(monkeypatch):
    seen_used = []
    stub_match(monkeypatch, lambda res, objs, used, **kw: seen_used.append(set(used)) or ("A", 0.0))
    tr = runner(StubSource([[cand(1, 200, 190)]]), skills=DemoSkills(place_status="ik_fail"), demo=DEMO)
    res, _ = run(tr)
    assert res["end"] == "FAULT" and tr._used == set()
    tr._used = {"A"}
    tr.source = StubSource([[cand(1, 200, 190)]])
    tr.skills.place_status = "ok"
    run(tr)
    assert seen_used[1] == set()


def test_never_matching_candidate_ends_instead_of_looping(monkeypatch):
    stub_match(monkeypatch, lambda *a, **kw: None)
    c = [cand(1, 200, 190)]
    sk = DemoSkills()
    res, _ = run(runner(StubSource([list(c)], [list(c)] * 20), skills=sk, demo=DEMO))
    assert res["end"] in ("no_objects", "no_demo_match") and sk.picks == []


def test_ambiguous_match_lowers_confidence_and_logs(monkeypatch):
    def fn(res, objs, used, *, info, chord_tol_mm, ambiguous_mm, angle_step_deg):
        info.update(event="US-MATCH-AMBIG", confidence_delta=-0.2)
        return "B", 0.0
    stub_match(monkeypatch, fn)
    sk, logs = DemoSkills(), []
    sk.ctl._emit = lambda kind, level, code, data: logs.append(code)
    run(runner(StubSource([[cand(1, 200, 190)]]), skills=sk, demo=DEMO))
    assert sk.picks[0][0].confidence == pytest.approx(0.7) and "US-MATCH-AMBIG" in logs


def test_real_match_demo_runs_in_the_runner():
    """진짜 match_demo(REQ-130): StubSource의 CHECK 결과(폭 30·길이 100, 각 10°)는 A(30×100)라 A 자리에 놓는다."""
    sk = DemoSkills()
    res, seen = run(runner(StubSource([[cand(1, 200, 190)]]), skills=sk, demo=DEMO))
    assert [o.id for o, *_ in sk.picks] == ["A"] and sk.places == [(360, 80, 90)] and res["picked"] == ["A"]
    assert next(e.detail.get("demo_id", "-") for e in seen if e.state == "CHECK" and e.result == "ok") == "A"


def test_candidates_beyond_pick_x_max_are_not_checked(monkeypatch):
    """실물 runs/20261204-031217: 놓는 구역 쪽 거짓 후보 (334, 214)를 CHECK하지 않는다. 목록이 없으면 지금처럼 확인한다."""
    stub_match(monkeypatch, lambda *a, **kw: ("A", 0.0))
    assert DEMO.pick_x_max_mm == 245
    src = StubSource([[cand(1, 334, 214), cand(2, 200, 190)]])
    _, seen = run(runner(src, skills=DemoSkills(), demo=DEMO))
    assert "check:us-2" in src.calls and "check:us-1" not in src.calls
    first = next(e for e in seen if e.state == "DECIDE")
    assert "x 245mm 초과 1개" in first.detail["reason"] and [r["reachable"] for r in first.detail["objects"]] == [False, True]
    only_far = StubSource([[cand(1, 334, 214)]], [[cand(1, 334, 214)]])
    res, seen = run(runner(only_far, skills=DemoSkills(), demo=DEMO))
    assert res["end"] == "no_objects" and not [c for c in only_far.calls if c.startswith("check:")]
    off = StubSource([[cand(1, 334, 214)]])
    run(runner(off, skills=UsSkills()))
    assert "check:us-1" in off.calls


def test_width_only_drops_the_length_face(tmp_path):
    cfg = parallel_cfg(tmp_path, "grasp_approach: auto\n")
    _d, ctl, sk = rig(cfg)
    try:
        faces = []
        sk._tilted_pick_plan = lambda obj, face, D, n, beta: faces.append(face)
        c = DetectedObject("C", 200.0, 190.0, 0.0, 50.0, 80.0, 1.0, "ultrasonic", 40.0)
        sk._approach(c, [(375.0, 160.0)], width_only=True)
        assert set(faces) == {"width"}
        faces.clear()
        sk._approach(c, [(375.0, 160.0)])
        assert set(faces) == {"width", "length"}
    finally:
        ctl.close()


def body_gap(p, item):
    """점과 자리에 놓인 물체 바닥 사각형(긴 축: slot.yaw - 90)의 거리."""
    s = item["slot"]
    return _rect_gap(p, (s["x_mm"], s["y_mm"], item["width_mm"], item["length_mm"], s["yaw_deg"] - 90))


@pytest.mark.slow
@pytest.mark.parametrize("order", ["ABC", "ACB", "BAC", "BCA", "CAB", "CBA"])
def test_sim_places_all_three_at_their_slots_with_yaw(tmp_path, order):
    """가상 팔(병렬): 세 물체를 차례로 정해진 자리·yaw에 놓는다(옛 방식·제자리 열기 없이). 낮게(< 높이 40) 지나는 턱 끝이 먼저 놓은 물체 사각형에서 JAW_HALF_MM 이상 떨어진다."""
    d, ctl, sk = rig(parallel_cfg(tmp_path))
    sk.ws = load_workspace("config/workspace.yaml")
    ev, items = [], {o["id"]: o for o in DEMO.objects}
    ctl.on_event = lambda kind, level, code, data: ev.append((code, data))
    try:
        for n, i in enumerate(order):
            o = items[i]
            slot = (o["slot"]["x_mm"], o["slot"]["y_mm"])
            d.grip_block = sk.gripper_for_width(o["width_mm"])
            assert sk.pick(DetectedObject(i, 150.0, 190.0, 0.0, o["width_mm"], o["length_mm"], 1.0, "ultrasonic", 40.0), [slot], width_only=True).status == "ok"
            start = len(d.log)
            ev.clear()
            assert sk.place_at(*slot, yaw=o["slot"]["yaw_deg"]).status == "ok"
            d.grip_block = None
            assert sk.last_place_yaw_deg % 180 == o["slot"]["yaw_deg"] % 180 and math.dist(sk.last_place_xy, slot) < 1e-6
            assert sk.last_place_angle_deg == pytest.approx((o["slot"]["yaw_deg"] - 90) % 180)  # 긴 축: A는 x, C는 y
            assert not [c for c, _ in ev if c in ("ARM-PLACE-LEGACY", "ARM-OPENING-PATH-FALLBACK", "ARM-PLACE-LOW-LIFT")]
            low = [t for q in d.log[start:] for t in sk.kin.jaw_tips_at(q) if t[2] - sk.cfg.table_z_mm < o["height_mm"]]
            gaps = {j: round(min(body_gap(t, items[j]) for t in low), 1) for j in order[:n]}
            path = [x for c, x in ev if c == "ARM-OPENING-PATH"][-1]
            print(order, i, "clearance_mm", path["clearance_mm"], "route", path["route"], "턱 끝-이웃 사각형", gaps)
            assert all(g >= JAW_HALF_MM - 0.5 for g in gaps.values()), (i, gaps)  # 0.5: 틱 사이 서보 지연·FK 오차
    finally:
        ctl.close()


def test_opening_check_sees_the_long_side_of_a_placed_object(tmp_path):
    """C(40×80, 긴 축 y) 자리 아래쪽: 폭/2 원(20)으로는 안 닿고 사각형으로는 닿는 점."""
    _d, ctl, sk = rig(parallel_cfg(tmp_path))
    try:
        sk.placed = [(375.0, 160.0, 20.0)]
        tip = [(362.0, 120.3, 0.0)]
        assert sk._tips_hit(tip) is None  # 크기를 모르면 예전 원
        sk.placed_size[(375.0, 160.0)], sk.placed_angle[(375.0, 160.0)] = (40.0, 80.0), 90.0
        assert sk._tips_hit(tip) == (375.0, 160.0) and sk._tips_hit([(362.0, 113.0, 0.0)]) is None
    finally:
        ctl.close()


def test_carry_lift_counts_placed_objects(tmp_path):
    """12-04 실물: 놓은 물체를 안 세어 40mm만 들어 간섭했다. 남은·놓은 물체 가운데 가장 높은 것 + 25mm."""
    _d, ctl, sk = rig(parallel_cfg(tmp_path))
    try:
        assert sk._carry_lift() == sk.cfg.approach_height_mm
        sk.placed, sk.placed_height = [(360.0, 80.0, 20.0)], {(360.0, 80.0): 40.0}
        assert sk._carry_lift() == 65.0
    finally:
        ctl.close()


@pytest.mark.parametrize("truth", ["A", "C"])
def test_real_match_demo_never_swaps_30x100_and_40x80(truth):
    """A를 30×100으로 바꾼 뒤(2026-12-04): 5° 간격 모든 방향에서 폭·길이 오차 ±3mm까지 A와 C가 서로 뒤바뀌지 않고, 오차가 없으면 정확히 맞힌다.
    C의 45° 부근 두 선(56.6/56.6)은 오차가 있으면 B(50×50)와 헷갈릴 수 있다(B와 C의 기하, A 변경과 무관)."""
    o = next(o for o in DEMO.objects if o["id"] == truth)
    other = {"A": "C", "C": "A"}[truth]
    for off, e3, e4 in itertools.product(range(0, 180, 5), (-3, 0, 3), (-3, 0, 3)):
        c3, c4 = _chord(o["width_mm"], o["length_mm"], off) + e3, _chord(o["width_mm"], o["length_mm"], off + 90) + e4
        got = match_demo(DetectedObject("x", 200.0, 190.0, 30.0, c4, c3, 1.0, "ultrasonic"), DEMO.objects, set(), **DEMO.match)
        assert got is not None and got[0] != other, (off, e3, e4, got)
        if truth == "A" or e3 == e4 == 0:
            assert got[0] == truth, (off, e3, e4, got)
