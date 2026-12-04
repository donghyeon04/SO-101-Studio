"""REQ-025: 작업 실행의 CHECK·RESCAN·prefetch·note_failure·give_up (스텁으로 논리를, 마지막 시험은 --sim 팔과 FakeESP32로 끝까지)."""
import dataclasses
import json
import math
import threading
import time
import types
from dataclasses import replace

import pytest
from test_skills import LEGACY_TABLE_Z_MM
from test_task import OK, WS, StubSkills, run

from so101_studio.arm.sim_driver import SimDriver
from so101_studio.core.config import load_robot
from so101_studio.core.events import EventBus
from so101_studio.core.types import DetectedObject, MotionResult, ScanResult, ToolPose
from so101_studio.perception.base import PathSegment
from so101_studio.perception.ultrasonic.model import Box
from so101_studio.service.arm_service import ArmService
from so101_studio.service.studio import Studio
from so101_studio.service.ultrasonic import make_ultrasonic_source
from so101_studio.task.runner import TaskRunner

OFFSET = {"x": 0.0, "y": 30.0, "z": 55.0}


def cand(i, x=300.0, y=200.0):
    return DetectedObject(f"us-{i}", x, y, None, 0.0, 0.0, 0.2, "ultrasonic")


class StubProbe:
    def __init__(self, src, c):
        self.src, self.c, self.sent, self.fed, self.aborted, self.statuses = src, c, 0, [], False, []

    def next_segment(self):
        self.sent += 1
        return PathSegment([(0.0, 0.0), (10.0, 0.0)], 55.0, 100.0) if self.sent == 1 else None

    def feed(self, poses, status="ok", reason=None): self.fed.append(poses), self.statuses.append(status)
    def abort(self): self.aborted = True

    @property
    def status(self): return "ok" if self.src.exists.get(self.c.id, True) else "empty"

    def result(self):
        x, y = self.src.moved.get(self.c.id, (self.c.x_mm, self.c.y_mm))  # moved: CHECK가 바로잡은 확정 위치
        return DetectedObject(self.c.id, x, y, 10.0, 30.0, 100.0, 0.9, "ultrasonic") if self.status == "ok" else None


class StubSource:
    """scans: scan()이 차례로 돌려줄 후보 목록, rescans: rescan()이 차례로 돌려줄 목록."""
    name = "stub-us"
    cfg = types.SimpleNamespace(radar=types.SimpleNamespace(rescan_home=True), arm_sensor_offset_mm=OFFSET)
    bus = None

    def __init__(self, scans, rescans=(), exists=None, give_up_after=None):
        self.scans, self.rescans, self.exists, self.give_up_after = list(scans), list(rescans), exists or {}, give_up_after
        self.calls, self.failures, self.probes, self.prefetch_fn = [], [], [], None
        self.moved = {}  # {id: (x, y)}: CHECK가 바로잡은 확정 위치

    def connect(self): ...
    def calibrate(self): return {}
    def close(self): ...
    def begin_cycle(self): self.calls.append("begin_cycle")
    def notify_picked(self, oid): self.calls.append(f"picked:{oid}")
    def scan(self): self.calls.append("scan"); return ScanResult(self.scans.pop(0) if self.scans else [], 0.5)
    def rescan(self): self.calls.append("rescan"); return ScanResult(self.rescans.pop(0) if self.rescans else [], 0.5)
    def start_check(self, c): self.calls.append(f"check:{c.id}"); p = StubProbe(self, c); self.probes.append(p); return p
    def prefetch(self, fn): self.calls.append("prefetch"); self.prefetch_fn = fn
    def note_failure(self, x, y): self.failures.append((x, y))

    @property
    def give_up(self): return self.give_up_after is not None and len(self.failures) >= self.give_up_after


class StubArm:
    def __init__(self, status="ok", on_follow=None):
        self.ctl, self.status, self.on_follow, self.offset, self.paths = types.SimpleNamespace(trace=None), status, on_follow, None, []
        self.last_path = None

    def set_sensor_offset(self, off): self.offset = off

    def arm_links(self, q=None): return [(1.0, 2.0)]


    def follow_path(self, pts, z, v, yaw):
        self.paths.append((pts, z, v, yaw))
        if self.on_follow:
            self.on_follow()
        self.last_path = MotionResult(self.status, 0.0, ToolPose(0, 0, 0, 0))
        return [] if self.status != "ok" else [object()]


class UsSkills(StubSkills):
    def radar_clear(self): self.calls.append("radar_clear"); return OK


def runner(src, arm=None, skills=None, **kw):
    return TaskRunner(skills or UsSkills(), src, WS, EventBus(), arm=arm or StubArm(), **kw)


def states(seen): return [(e.state, e.object_id, e.result) for e in seen]


def test_check_confirms_then_picks_with_prefetch_and_offset():
    src, arm = StubSource([[cand(1)], []]), StubArm()
    res, seen = run(runner(src, arm, UsSkills()))
    assert arm.offset == OFFSET and src.calls[0] == "begin_cycle"
    assert [s for s in states(seen) if s[0] in ("CHECK", "PICK", "PLACE")] == [
        ("CHECK", "us-1", None), ("CHECK", "us-1", "ok"), ("PICK", "us-1", None), ("PLACE", "us-1", None), ("PLACE", "us-1", "ok")]
    assert arm.paths == [([(0.0, 0.0), (10.0, 0.0)], 55.0, 100.0, None)] and len(src.probes[0].fed) == 1 and src.probes[0].fed[0]
    assert src.calls.index("prefetch") < src.calls.index("picked:us-1") and callable(src.prefetch_fn)
    assert src.prefetch_fn(0) == [(1.0, 2.0)]  # 기록이 비어도(틱 전) 지금 자세로 답한다
    assert res["picked"] == ["us-1"] and arm.ctl.trace is None  # 끝나면 틱 기록을 뗀다


def test_record_dir_follows_the_run_folder_across_reconnects_but_not_a_truth_dir():
    """GUI는 다시 연결하면 TaskRunner만 새로 만들고 소스는 그대로 쓴다: 자동으로 넣은 record_dir은 새 실행 폴더로 바뀌고, 정답 기록이 지정한 폴더는 그대로다."""
    src = StubSource([[]])
    src.record_dir = None
    for n in (1, 2):
        arm = StubArm()
        arm.logger = types.SimpleNamespace(dir=f"runs/{n}")
        src.scans = [[]]
        run(runner(src, arm))
        assert src.record_dir == f"runs/{n}"
    src.record_dir, arm.logger = "truth", types.SimpleNamespace(dir="runs/3")  # 사람이 정한 폴더
    src.scans = [[]]
    run(runner(src, arm))
    assert src.record_dir == "truth"


def test_empty_check_drops_candidate_and_redecides_without_rescan():
    src = StubSource([[cand(1, 300, 190), cand(2, 300, 230)], []], exists={"us-1": False})
    res, seen = run(runner(src))
    assert res["picked"] == ["us-2"]
    assert src.calls.count("scan") == 2 and "rescan" not in src.calls[: src.calls.index("check:us-2")]
    assert ("CHECK", "us-1", "empty") in states(seen)


def test_far_candidate_is_checked_with_margin_and_picked_only_if_confirmed_inside_pick_reach():
    """REQ-065: 확인 전 후보는 집기 범위 최대(250) + 여유(60)까지 고른다. 집는 것은 CHECK가 확정한 위치가 집기 범위 안일 때만."""
    src = StubSource([[cand(1, 250, 325), cand(2, 300, 320), cand(3, 300, 400)], []])  # 반경 약 280·270(여유 안)·350(여유 밖). 1과 2는 40mm 넘게 떨어져 있다
    src.moved = {"us-1": (300.0, 280.0)}  # us-1은 실제 반경 230, us-2는 그대로 270(집기 범위 밖)
    res, seen = run(runner(src))
    assert res["picked"] == ["us-1"]
    assert ("CHECK", "us-2", "unreachable") in states(seen) and "check:us-3" not in src.calls
    decide = next(e for e in seen if e.state == "DECIDE")
    assert [r["reachable"] for r in decide.detail["objects"]] == [True, True, False]


def test_spot_confirmed_out_of_reach_is_not_checked_again_under_a_new_id():
    """실물 runs/20261204-034324: 확정 위치가 집기 범위 밖인 물체를 RESCAN마다 새 id로 다시 CHECK했다. 그 후보·확정 자리 40mm 안은 이번 실행 동안 고르지 않는다."""
    src = StubSource([[cand(1, 300, 330)]], rescans=[[cand(2, 302, 332), cand(3, 300, 345)]])
    src.moved = {"us-1": (300.0, 370.0)}  # 확정 위치는 범위 밖. us-2는 후보 자리 옆, us-3은 확정 자리 옆(25mm)
    tr = runner(src)
    res, _ = run(tr)
    assert res["end"] == "no_objects" and [c for c in src.calls if c.startswith("check:")] == ["check:us-1"]
    tr.source = StubSource([[cand(4, 300, 330)]])  # 실행을 다시 시작하면 다시 본다
    run(tr)
    assert "check:us-4" in tr.source.calls


def test_rescan_when_no_candidate_once_then_done():
    src, sk = StubSource([[]], rescans=[[]]), UsSkills()
    res, seen = run(runner(src, skills=sk))
    assert sk.calls == ["radar_clear", "radar_clear"] and "park" not in sk.calls  # 첫 사이클 PREPARE와 RESCAN 모두 radar_clear (결정 0039)
    assert res["end"] == "no_objects" and src.calls.count("rescan") == 1
    assert [s[0] for s in states(seen)].count("RESCAN") == 1


def test_rescan_finds_candidate_then_may_rescan_again_later():
    src = StubSource([[], []], rescans=[[cand(1)], []])
    res, _ = run(runner(src))
    assert res["picked"] == ["us-1"] and src.calls.count("rescan") == 2  # 찾은 뒤에는 다시 할 수 있다


def test_rescan_off_goes_straight_to_done():
    src = StubSource([[]])
    src.cfg = types.SimpleNamespace(radar=types.SimpleNamespace(rescan_home=False), arm_sensor_offset_mm=OFFSET)
    res, _ = run(runner(src))
    assert res["end"] == "no_objects" and "rescan" not in src.calls


def test_pick_failure_calls_note_failure_and_give_up_ends_run():
    src = StubSource([[cand(1)], [cand(2)], [cand(3)], [cand(4)]], give_up_after=2)
    res, seen = run(runner(src, skills=UsSkills(pick_status="no_object")))
    assert res["end"] == "give_up" and len(src.failures) == 2 and src.failures[0] == (300.0, 200.0)
    assert seen[-1].state == "DONE" and seen[-1].result == "give_up"


def test_unreachable_segment_feeds_empty_and_goes_on():
    src, arm = StubSource([[cand(1)], []]), StubArm(status="out_of_bounds")
    run(runner(src, arm))
    assert src.probes[0].fed == [[]] and not src.probes[0].aborted
    assert src.probes[0].statuses == ["out_of_bounds"]  # REQ-068: follow_path 결과 상태를 Probe.feed에 넘긴다


def test_reachable_segment_feeds_ok_status():
    src = StubSource([[cand(1)]])
    run(runner(src))
    assert src.probes[0].statuses == ["ok"]


def test_stop_during_check_aborts_probe_and_ends_stopped():
    src, arm = StubSource([[cand(1)]]), StubArm(status="stopped")
    r = runner(src, arm)
    arm.on_follow = r.stop
    res, seen = run(r)
    assert res["end"] == "STOPPED" and src.probes[0].aborted and seen[-1].state == "STOPPED"
    assert "picked:us-1" not in src.calls


def test_fault_during_check_aborts_probe_and_ends_fault():
    src, arm = StubSource([[cand(1)]]), StubArm(status="fault")
    res, seen = run(runner(src, arm))
    assert res["end"] == "FAULT" and src.probes[0].aborted and seen[-1].state == "FAULT"


def test_exception_in_check_aborts_probe_and_propagates():
    src, arm = StubSource([[cand(1)]]), StubArm()
    arm.on_follow = lambda: (_ for _ in ()).throw(RuntimeError("읽기 실패"))
    r = runner(src, arm)
    try:
        run(r)
    except RuntimeError:
        pass
    else:
        raise AssertionError
    assert src.probes[0].aborted and arm.ctl.trace is None


def test_source_without_check_runs_as_before():
    from test_task import ListSource, obj

    sk = StubSkills()
    res, seen = run(TaskRunner(sk, ListSource([obj(1, 300, 190)]), WS, EventBus()))
    assert res["picked"] == ["obj-1"] and not {"CHECK", "RESCAN"} & {e.state for e in seen}


# ---- --sim 팔 + FakeESP32 (실제 시간으로 돈다: 레이더 회전과 팔 이동)
CFG = replace(load_robot("config/robot.yaml", gripper="single_jaw"), table_z_mm=LEGACY_TABLE_Z_MM)  # 옛 받침·단동식 기하로 잡은 배치 (REQ-098)
# 모서리 간격 50·55mm(설계 조건 안). 옛 배치 [(420,190,0),(330,250,90),(330,150,0)]는 간격 14·35mm라 센서 높이 154.5mm에서 이웃이 합쳐 보였다 (REQ-065)
SPREAD = [(180, 170, 0), (330, 270, 90), (330, 150, 0)]  # 팔 원점(300, 50) 기준. 대기 자세 팔 끝(300, 269)이 레이더 정면을 가려서 가운데(방위 90°) 물체는 못 찾는다: 비켜 둔다


class ReadFails(SimDriver):
    fail = False

    def read_joints(self):
        if self.fail:
            raise ConnectionError("read timeout")
        return super().read_joints()


def sim_studio(tmp_path, driver=SimDriver, spread=SPREAD, cfg=CFG):
    boxes = [Box(x, y, a, 30, 100) for x, y, a in spread]
    arm = ArmService(driver(cfg.poses["home"]), cfg, WS, speed_pct=100, log_root=str(tmp_path / "runs"))
    assert arm.connect()[0]
    src = make_ultrasonic_source(arm, sim=True, boxes=boxes)
    st = Studio(arm, src, dry_run=True)
    st.task.demo = None  # 가상 ESP32 상자는 시연 물체가 아니다
    return st, src, arm


@pytest.mark.slow
def test_sim_three_objects_end_to_end(tmp_path):
    st, src, arm = sim_studio(tmp_path)
    seen, us = [], []
    st.bus.subscribe("task", seen.append)
    for t in ("us.candidates", "us.check_path", "us.check_result"):
        st.bus.subscribe(t, lambda e, t=t: us.append(t))
    res = st.start(blocking=True)
    assert res["end"] in ("no_objects", "give_up") and len(res["picked"]) == 3, res
    kinds = {e.state for e in seen}
    assert {"CHECK", "PICK", "PLACE", "DONE"} <= kinds
    assert [e.state for e in seen].count("PREPARE") == 1  # radar_clear 이동은 첫 사이클 한 번뿐(끝의 RESCAN은 따로)
    assert {"us.candidates", "us.check_path", "us.check_result"} <= set(us)  # source에 bus가 이어졌다
    assert not src.esp.boxes  # 집어 간 물체는 가상 작업대에서도 사라졌다
    rows = [r for r in st.summary.to_dict(res)["per_object"] if r.get("check") == "ok"]  # 확인에 실패한 후보 행도 있을 수 있다
    assert len(rows) == 3 and all(r["check_s"] > 0 and r["radar_s"] > 0 for r in rows)
    arm.disconnect()


@pytest.mark.slow
def test_sim_run_keeps_check_raw_data_in_the_run_folder(tmp_path):
    st, src, arm = sim_studio(tmp_path)
    st.start(blocking=True)
    run = arm.logger.dir
    assert src.record_dir == run
    files = sorted((run / "checks").glob("*.json"))
    assert files and list((run / "scans").glob("*.json"))
    data = json.loads(files[0].read_text(encoding="utf-8"))
    pts = [p for s in data["segments"] for p in s["points"]]
    assert pts and all(len(p) == 4 for p in pts) and data["candidate"] and data["status"]  # 점마다 (x, y, 센서 z, d)
    arm.disconnect()


@pytest.mark.slow
def test_sim_three_objects_with_self_contact_check(tmp_path):
    """REQ-121: 손–몸 자기 접촉 검사(self_clear_mm 0)를 켜도 세 물체를 다 집는다. 거부된 확인 단계는 yaw를 바꿔 다시 간다."""
    st, src, arm = sim_studio(tmp_path, spread=[(180, 170, 0), (330, 270, 90), (390, 200, 0)], cfg=replace(CFG, self_clear_mm=0.0))  # 반경 150 안쪽 물체는 집기가 자기 접촉으로 막힌다(REQ-120, 팔)
    assert arm.collision.self_clear_mm == 0.0
    probes, orig = [], src.start_check
    src.start_check = lambda c: probes.append(orig(c)) or probes[-1]
    res = st.start(blocking=True)
    assert res["end"] in ("no_objects", "give_up") and len(res["picked"]) == 3, res
    assert any(p.info.get("self_retry") for p in probes)  # 자기 접촉 거부가 실제로 나 yaw를 바꿔 다시 갔다(안 나면 이 시험이 아무것도 안 보는 것)
    arm.disconnect()


def _in_check(arm):
    end = time.time() + 60
    while arm.ctl.tap is None and time.time() < end:
        time.sleep(0.01)
    time.sleep(0.2)


@pytest.mark.slow
def test_sim_stop_during_check_sends_stop_to_esp32(tmp_path):
    st, src, arm = sim_studio(tmp_path)
    th = threading.Thread(target=lambda: st.start(blocking=False) or None)
    th.start(); th.join()
    _in_check(arm)
    st.stop()
    st._thread.join(30)
    assert st.result["end"] == "STOPPED" and src.esp._stream is None and not src._checking
    arm.disconnect()


@pytest.mark.slow
def test_sim_read_failure_during_check_faults_and_stops_esp32(tmp_path):
    st, src, arm = sim_studio(tmp_path, ReadFails)
    st.start(blocking=False)
    _in_check(arm)
    arm.driver.fail = True
    st._thread.join(30)
    assert st.result["end"] == "FAULT" and src.esp._stream is None and not src._checking
    arm.driver.fail = False
    arm.disconnect()


@pytest.mark.slow
def test_sim_front_object_is_found_by_first_scan_with_radar_clear(tmp_path):
    """레이더 정면(방위 90°, 앞 200mm) 물체: park 자세의 팔 끝(300,269)에는 가려지지만 radar_clear에서는 첫 SCAN에서 후보로 나온다 (결정 0039)."""
    st, src, arm = sim_studio(tmp_path, spread=[(300, 200, 90)])
    seen = []
    st.bus.subscribe("task", seen.append)
    first = []
    st.bus.subscribe("us.candidates", lambda e: first.append(e) if not first else None)
    res = st.start(blocking=True)
    assert len(first[0]["objects"]) == 1 and res["picked"], res
    assert not src.esp.boxes
    arm.disconnect()


def test_radar_clear_only_on_first_cycle_rescan_and_after_pick_failure():
    # 물체 3개: PLACE 뒤에는 PREPARE 없이 바로 SCAN. radar_clear는 첫 사이클과 끝의 RESCAN 두 번뿐
    sk = UsSkills()
    src = StubSource([[cand(1)], [cand(2)], [cand(3)], []], rescans=[[]])
    res, seen = run(runner(src, skills=sk))
    assert res["picked"] == ["us-1", "us-2", "us-3"] and sk.calls.count("radar_clear") == 2
    assert [e.state for e in seen].count("PREPARE") == 1
    first_place = sk.calls.index("place")
    assert "radar_clear" not in sk.calls[first_place:sk.calls.index("pick:us-3")]  # 놓은 뒤 다음 후보로 바로 간다


def test_pick_failure_returns_to_radar_clear_before_next_scan():
    sk = UsSkills(pick_status="no_object")
    src = StubSource([[cand(1)], [cand(2)]], give_up_after=1)
    run(runner(src, skills=sk))
    assert sk.calls.count("radar_clear") == 2 and sk.calls.index("radar_clear", 1) > sk.calls.index("pick:us-1")


def test_manual_source_still_parks_every_cycle():
    from test_task import ListSource, obj

    sk = StubSkills()
    run(TaskRunner(sk, ListSource([obj(1, 300, 190), obj(2, 250, 210)]), WS, EventBus()))
    assert sk.calls.count("park") == 3  # 물체 2개 + 마지막 빈 스캔 앞


@pytest.mark.slow
def test_sim_left_far_object_check_goes_through_from_radar_clear(tmp_path):
    """방위 약 145°·반경 170mm 물체: radar_clear에서 출발하는 첫 CHECK의 접근 IK가 풀려 확인이 끝까지 간다 (REQ-030, plan_goto 여러 시드)."""
    st, _src, arm = sim_studio(tmp_path, spread=[(161, 148, 0)])
    res = []
    st.bus.subscribe("us.check_result", res.append)
    out = st.start(blocking=True)
    ok = [r for r in res if r["status"] == "ok"]  # 레이더가 유령 후보를 함께 낼 수 있어 확인 결과 중 성공이 있는지 본다
    assert ok and out["picked"], (res, out)
    assert math.dist((ok[0]["object"]["x_mm"], ok[0]["object"]["y_mm"]), (161, 148)) < 30
    arm.disconnect()


@pytest.mark.slow
def test_drop_zone_is_not_a_candidate_and_follows_reload(tmp_path):
    """REQ-045: 배출 구역에 놓인 물체가 다음 스캔에서 후보가 되지 않는다(전에는 같은 물체를 다시 집으러 갔다). 구역을 옮기면 예전 구역은 풀린다."""
    zone = WS.drop_zones["right"]
    boxes = [Box(zone["x_mm"], zone["y_mm"], 0, 30, 100)]
    arm = ArmService(SimDriver(CFG.poses["home"]), CFG, WS, speed_pct=100, log_root=str(tmp_path / "runs"))
    assert arm.connect()[0]
    src = make_ultrasonic_source(arm, sim=True, boxes=boxes)
    st = Studio(arm, src, dry_run=True)
    st.task.demo = None
    src.ignore_zones = [(10.0, 10.0, 5.0)]  # 소스 고유 영역은 남는다
    assert any(math.hypot(o.x_mm - zone["x_mm"], o.y_mm - zone["y_mm"]) < 60 for o in src.scan().objects)  # 넘기기 전에는 후보(시험이 의미 있다). 구역(x 480)이 판(425) 밖이라 가까운 면 쪽 439로 잡혀 중심에서 41mm다
    st.task.refresh_ignore_zones()
    st.task.refresh_ignore_zones()  # 두 번 불러도 겹치지 않는다
    mine = (zone["x_mm"], zone["y_mm"], math.hypot(zone["w_mm"] / 2, zone["h_mm"] / 2) + WS.safety_margin_mm)  # 사각형 구역: 반 대각선 + 안전 여유 (11.3.5)
    assert src.ignore_zones == [(10.0, 10.0, 5.0), mine]
    assert src.scan().objects == []  # 구역 안이라 무시
    st.task.ws = dataclasses.replace(WS, drop_zones={"right": {"x_mm": 100.0, "y_mm": 300.0}})  # reload_workspace가 하는 일
    st.task.refresh_ignore_zones()
    assert src.ignore_zones == [(10.0, 10.0, 5.0), (100.0, 300.0, WS.drop_zone_ignore_radius_mm)]  # 예전 (500,150)은 사라졌다
    arm.disconnect()
