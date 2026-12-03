"""REQ-126 병렬 집기 감지(arm-software-spec 6.6 "병렬 집기 감지", 결정 0078): lo까지 밀어 멈춘 턱 폭으로 판정한다."""
import time
from dataclasses import replace

import pytest
from test_skills import Recorder
from test_workbench_bin import WS

from so101_studio.arm.kinematics import Kinematics
from so101_studio.arm.motion import MotionController
from so101_studio.arm.safety import Safety
from so101_studio.arm.skills import Skills
from so101_studio.core.config import load_robot
from so101_studio.core.types import DetectedObject

CFG = load_robot("config/robot.yaml")  # 기본 parallel, grip_detect stall
LO = CFG.joint_limits_deg["gripper"][0]


def obj(w=30.0, length=100.0, h=40.0, x=215.0, y=160.0):
    return DetectedObject("a", x, y, 0.0, w, length, 1.0, "manual", h)


def setup(cfg=CFG, block_mm=None, driver=Recorder):
    """test_workbench_bin.rig와 같은 배치. driver로 그리퍼가 늦게 따라오는 드라이버를 줄 수 있다."""
    kin = Kinematics(cfg.urdf, WS.base, cfg.joint_limits_deg)
    d = driver(cfg.poses["home"])
    ctl = MotionController(d, kin, Safety(cfg.joint_limits_deg, WS, kin, z_floor_mm=cfg.tip_floor_mm, table_z_mm=cfg.table_z_mm), cfg.control_hz)
    sk = Skills(ctl, kin, cfg, WS, speed_pct=100)
    d.grip_block = None if block_mm is None else sk.gripper_for_width(block_mm)
    ev = []
    ctl.on_event = lambda kind, level, code, data: ev.append((code, level, data))
    return d, ctl, sk, ev


def codes(ev, code):
    return [x[2] for x in ev if x[0] == code]


def test_verdict_table_first_matching_row():
    _d, ctl, sk, _ev = setup()
    try:
        v = sk._grip_verdict
        assert v(4.0, 30.0, 50.0) == "empty" and v(5.0, 0.0, 84.0) == "empty"
        assert v(46.0, 30.0, 50.0) == "on_top" and v(45.0, 30.0, 50.0) is None  # W + 15보다 넓으면 얹힘
        assert v(10.0, 30.0, 50.0) is None and v(9.9, 30.0, 50.0) == "short"  # W − 20 이상이면 쥔 것
        assert v(80.0, 0.0, 84.0) == "on_top" and v(79.0, 0.0, 84.0) is None  # W 모름: 벌린 폭 − 5
        assert v(12.0, 15.0, 35.0) is None  # 좁은 물체: 빈손 줄 다음 쥔 것 줄
    finally:
        ctl.close()


@pytest.mark.slow
@pytest.mark.parametrize("block, reason", [(None, "empty"), (8.0, "short"), (50.0, "on_top")])
def test_not_gripped_is_no_object_with_reason(block, reason):
    d, ctl, sk, ev = setup(block_mm=block)
    cmd_at_write = []
    real_set = d.set_gripper_torque_limit
    d.set_gripper_torque_limit = lambda v: (cmd_at_write.append(ctl._last.gripper), real_set(v))
    try:
        r = sk.pick(obj())
        assert r.status == "no_object", r
        (warn,) = codes(ev, "ARM-PICK-NO-GRIP")
        assert set(warn) == {"open_mm", "closed_mm", "reason"} and warn["reason"] == reason
        info = sk.last_pick_info
        assert info["no_grip"] is True and info["reason"] == reason and info["contact"] is False and "closed_mm" in info
        assert sk.grip is None and ctl.grip_hold is None and not codes(ev, "ARM-PICK-GRIP")
        assert d.torque_limit_writes[:2] == [CFG.gripper_squeeze_torque, CFG.gripper_hold_torque]
        assert cmd_at_write[2] == pytest.approx(LO if block is None else d.grip_block, abs=0.6)  # 빈손은 끝(lo)에서 멈췄다. 원래 한계로 되돌릴 때 명령은 지금 위치(결정 0081 6)
    finally:
        ctl.close()


@pytest.mark.slow
def test_gripped_holds_at_contact_plus_preload_with_load_watch():
    d, ctl, sk, ev = setup(block_mm=30.0)
    orig = d.torque_limit
    try:
        assert sk.pick(obj(), sk.place_targets(zone="right")).status == "ok"
        (g,) = codes(ev, "ARM-PICK-GRIP")
        assert g["width_mm"] == 30.0 and g["closed_mm"] == pytest.approx(30.0, abs=0.5)
        block = d.grip_block
        assert ctl.grip_hold == pytest.approx(block - CFG.grip_preload_units) and sk.grip["held_gap"] == pytest.approx(30.0, abs=0.5)  # 멈춘 자리 + 예압(결정 0081)
        assert sk.last_pick_info["contact"] is True and sk.last_pick_info["closed_mm"] == pytest.approx(30.0, abs=0.5)
        assert sk.home().status == "ok"  # 쥔 채 옮긴다: 평소 부하(0)면 감시가 울리지 않는다
        assert not codes(ev, "ARM-GRIP-OVERLOAD-WARN")
        d.grip_load = 70.0  # gripper_load_warn_pct(60) 위: 쥔 동안에도 부하 감시가 켜져 있다(결정 0081 5, 0033 첫 단계 WARN)
        ctl.clock.sleep(CFG.gripper_load_s + 0.6)
        assert codes(ev, "ARM-GRIP-OVERLOAD-WARN")
        d.grip_load = 0.0
        assert sk.place("right").status == "ok"
        assert d.torque_limit_writes == [CFG.gripper_squeeze_torque, CFG.gripper_hold_torque, orig]
    finally:
        ctl.close()


@pytest.mark.slow
def test_unknown_width_uses_open_width():
    _d, ctl, sk, ev = setup(block_mm=30.0)
    try:
        assert sk.pick(obj(w=0.0)).status == "ok"
        assert codes(ev, "ARM-PICK-GRIP")[0]["width_mm"] == 0.0
    finally:
        ctl.close()


@pytest.mark.slow
@pytest.mark.parametrize("w", [30.0, 15.0])  # 15: 좁은 물체는 grip_empty_mm가 문턱
def test_object_lost_before_release_is_dropped(w):
    d, ctl, sk, ev = setup(block_mm=w)
    try:
        assert sk.pick(obj(w=w), sk.place_targets(zone="right")).status == "ok"
        d.grip_block = None
        r = sk.place("right")
        assert r.status == "stopped" and r.reason.startswith("dropped"), r
        assert codes(ev, "ARM-PLACE-DROPPED")
    finally:
        ctl.close()


def test_closing_goes_to_lo_at_full_speed_regardless_of_gripper_speed():
    _d, ctl, sk, _ev = setup()
    _d2, ctl2, sk2, _ev2 = setup(replace(CFG, gripper_speed_pct=30))
    try:
        o = obj()
        yaw = sk._pick_yaw(o)
        m = (1.0, 0.0)
        p, p2 = sk._plan_pick(o, yaw, m, False), sk2._plan_pick(o, yaw, m, False)
        assert p.closing.duration_s == pytest.approx(p2.closing.duration_s)
        assert p.closing.pts[-1][5] == pytest.approx(LO) and min(pt[5] for pt in p.closing.pts) >= LO - 1e-9  # 닫는 끝 = lo(관절 한계 아래로 명령하지 않는다)
        assert p.gap_end == pytest.approx(20.0)  # 들기 검사용 끝은 W − 10 그대로
    finally:
        ctl.close()
        ctl2.close()


class Laggy:
    """닫을 때 그리퍼가 rate(서보 값/초)로만 명령을 따라가는 SimDriver(로보나인처럼 경로보다 늦다)."""

    def __new__(cls, rate):
        class D(Recorder):
            def __init__(self, home):
                super().__init__(home)
                self._act, self._t = self._q.gripper, time.monotonic()

            def read_joints(self):
                now = time.monotonic()
                step = rate * (now - self._t)
                self._t = now
                self._act = max(self._act - step, self._q.gripper)  # 닫는 쪽만 늦다(여는 쪽은 바로)
                return replace(self._q, gripper=self._act)

        return D


@pytest.mark.slow
def test_slow_jaw_keeps_reading_after_the_path_ends():
    _d, ctl, sk, ev = setup(driver=Laggy(16.0))  # 약 13mm/s: 빈손이 벌린 50mm에서 끝까지 3.75초, 경로는 3.1초
    try:
        assert sk.pick(obj()).status == "no_object"
        (warn,) = codes(ev, "ARM-PICK-NO-GRIP")
        assert warn["reason"] == "empty" and not codes(ev, "ARM-PICK-CLOSE-TIMEOUT")  # 경로 끝에서 판정했으면 아직 움직이는 턱이라 short
    finally:
        ctl.close()


@pytest.mark.slow
def test_close_timeout_warns():
    _d, ctl, sk, ev = setup(driver=Laggy(10.0))  # 0.4/40ms로 멈춤도 아니고 경로 + 3초 안에 끝에 닿지도 못한다
    try:
        r = sk.pick(obj(w=0.0))  # 폭 모름: 84mm까지 벌려 10초 넘게 걸린다
        assert codes(ev, "ARM-PICK-CLOSE-TIMEOUT"), (r, [x[0] for x in ev])
        (t,) = codes(ev, "ARM-PICK-CLOSE-TIMEOUT")
        assert set(t) == {"elapsed_s", "closed_mm"} and t["closed_mm"] > 5.0
    finally:
        ctl.close()


@pytest.mark.slow
def test_auto_approach_judges_with_the_gripped_dimension():
    cfg = replace(CFG, grasp_approach="auto")
    _d, ctl, sk, ev = setup(cfg)
    try:
        o = obj(w=50.0, length=70.0, h=40.0)
        targets = sk.place_targets(zone="right")
        appr = sk._approach(o, targets)
        assert appr is not None
        sk.ctl.driver.grip_block = sk.gripper_for_width(appr.gap_c)
        assert sk.pick(o, targets).status == "ok"
        assert codes(ev, "ARM-PICK-GRIP")[0]["width_mm"] == pytest.approx(appr.gap_c, abs=0.1)
    finally:
        ctl.close()


def test_single_jaw_keeps_lag():
    assert load_robot("config/robot.yaml", gripper="single_jaw").grip_detect == "lag" and CFG.grip_detect == "stall"
