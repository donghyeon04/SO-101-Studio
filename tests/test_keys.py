import numpy as np
import pytest

from so101_studio.arm.sim_driver import SimDriver
from so101_studio.cli.keys import KeysSession
from so101_studio.core.config import load_robot, load_workspace
from so101_studio.core.types import ToolPose
from so101_studio.service.arm_service import ArmService
from so101_studio.service.targets import from_table, parse_target

CFG = load_robot("config/robot.yaml", gripper="single_jaw")  # 단동식 기하로 잰 기대값 (REQ-098: 기본은 parallel)
WS = load_workspace("tests/workspace_600x400.yaml")
CUR = ToolPose(300, 200, 50, 90, -90)


@pytest.fixture
def svc(tmp_path):
    s = ArmService(SimDriver(CFG.poses["home"]), CFG, WS, speed_pct=100, log_root=str(tmp_path))
    assert s.connect()[0]
    yield s
    s.disconnect()


def test_parse_absolute_and_relative_frames():
    p = parse_target("300 200 40", "table", WS.base, CUR)
    assert (p.x_mm, p.y_mm, p.z_mm, p.yaw_deg) == (300, 200, 40, 90)
    fx, fy = from_table(CUR.x_mm, CUR.y_mm, "robot", WS.base)
    r = parse_target("d 10 0 5", "robot", WS.base, CUR)  # 로봇 앞쪽 10mm
    assert from_table(r.x_mm, r.y_mm, "robot", WS.base) == pytest.approx((fx + 10, fy), abs=1e-6)
    assert r.z_mm == 55
    with pytest.raises(ValueError):
        parse_target("1 2", "table", WS.base, CUR)
    with pytest.raises(ValueError):
        parse_target("a b c", "table", WS.base, CUR)


def test_preview_does_not_move_and_flags_unreachable(svc):
    q0 = svc.status().joints
    ok_reason, q = svc.preview_tool(ToolPose(300, 150, 60, 90, -90))
    bad_reason, _ = svc.preview_tool(ToolPose(300, 390, 60, 90, -90))
    assert ok_reason is None and q is not None and bad_reason == "ik_fail"  # 작업대 앞쪽 끝(y=390)은 팔이 닿지 않는다
    assert svc.status().joints == q0


def test_coordinate_mode_moves_and_refuses(svc):
    out = []
    s = KeysSession(svc, 20, lambda k: False, lambda p: "", out=out.append)
    assert s.coord_line("300 150 60") is None
    t = svc.status().tool
    assert (t.x_mm, t.y_mm) == pytest.approx((300, 150), abs=4)
    q = svc.status().joints
    s.coord_line("300 5000 60")
    assert svc.status().joints == q and "이동하지 않음" in out[-1]
    assert s.coord_line("frame robot") is None and s.frame == "robot"
    assert s.coord_line("j") == "joint" and s.coord_line("x") == "quit"


def test_joint_mode_key_hold_then_tab_to_coord(svc):
    seq = iter([{"q"}] * 15 + [set(), {"tab"}])
    cur = {"v": set()}
    def key_down(k):
        if k == "x":  # 한 틱의 시작: 다음 입력 상태로 넘어간다
            cur["v"] = next(seq)
        return k in cur["v"] and k != "x"
    p0 = svc.status().joints.shoulder_pan
    s = KeysSession(svc, 20, key_down, lambda p: "", out=lambda *_: None, tick_s=0.02)
    assert s.joint_mode() == "jog"
    assert svc.status().joints.shoulder_pan > p0 + 1


def test_speed_commands(svc):
    s = KeysSession(svc, 20, lambda k: False, lambda p: "", out=lambda *_: None)
    s.coord_line("speed 40")
    s.coord_line("jog 35")
    assert svc.speed == 40 and s.speed == 35


def test_tool_axes_point_down_and_tool_moves_follow_them(svc):
    assert svc.move_tool(ToolPose(300, 150, 60, 90, -90)).status == "ok"  # 홈은 수직이 아니므로 수직 자세로 옮긴다
    q = svc.status().joints
    t = svc.status().tool
    ax = svc.kin.tool_axes(q)
    assert ax[:, 2] == pytest.approx((0, 0, -1), abs=0.05)  # 수직 자세: 도구 앞 = 아래
    p = parse_target("d 0 0 10", "tool", WS.base, t, axes=ax)  # 도구 앞으로 10mm = 아래 10mm
    assert p.z_mm == pytest.approx(t.z_mm - 10, abs=2)
    with pytest.raises(ValueError):
        parse_target("300 200 40", "tool", WS.base, t, axes=ax)


def test_height_is_above_the_table_and_tip_is_below_the_reference_point(svc):
    ref = svc.point_pose(300, 150, 20, frame="table", tcp="ref")
    tip = svc.point_pose(300, 150, 20, frame="table", tcp="tip")
    assert ref.z_mm == pytest.approx(20 + CFG.table_z_mm)
    assert tip.z_mm > ref.z_mm  # 끝점이 기준점보다 아래이므로 같은 높이면 기준점이 더 위
    assert np.isclose(tip.z_mm - ref.z_mm, 7.3, atol=0.5)
    assert svc.point_pose(300, 150, 20, frame="world", tcp="ref") == ref


@pytest.mark.slow
def test_powertest_runs_in_sim_and_writes_csv(svc, monkeypatch):
    from so101_studio.cli import powertest

    monkeypatch.setattr(powertest, "SETTLE_S", 0.2)
    svc.safety.collision.set_scene(None)  # 이 시험은 바닥 검사만 본다(시험 작업대 600x400에 실물 레이더 자리가 얹혀 스윙이 스친다). 실물 장면은 아래 시험
    out = []
    res = powertest.run_powertest(svc, repeats=1, out=out.append)
    assert set(res["moves"]) == {"ok"} and res["baseline_v"] == 12.0 and res["sample_hz"] > 20
    assert svc.driver.acceleration == CFG.servo_acceleration  # 시험 뒤 서보 가속 한계를 되돌린다
    assert svc.safety.check_xy and svc.safety.max_step_deg == 5.0  # 안전 검사도 되돌린다
    assert res["skipped"] == []  # 끝까지 편 자세도 바닥 검사를 통과한다
    assert (svc.logger.dir / "powertest.csv").exists()


def test_powertest_swings_pass_the_safety_check_on_the_real_table(tmp_path):
    """실물 작업대·장면(config/workspace.yaml, 레이더 결정 0077)에서 SWINGS가 모두 지나고 처음 자세로 돌아온다(건너뛰는 자세 없음)."""
    from so101_studio.arm.sim_driver import SimDriver
    from so101_studio.arm.trajectory import move_j
    from so101_studio.cli import powertest
    from so101_studio.core.types import JointState
    from so101_studio.service.arm_service import ArmService

    cfg = load_robot("config/robot.yaml")  # 실물 기본 그리퍼(parallel)
    s = ArmService(SimDriver(cfg.poses["home"]), cfg, load_workspace("config/workspace.yaml"), speed_pct=100, log_root=str(tmp_path))
    assert s.connect()[0]
    try:
        here = start = JointState(*cfg.poses["home"])
        with s.safety.relaxed(check_xy=False, max_step_deg=8.0):
            for q in [*(JointState(*v) for v in powertest.SWINGS), start]:
                assert s.safety.check_path(move_j(here, q, powertest.V_MAX_DEG_S, powertest.A_MAX_DEG_S2)) is None, q
                here = q
    finally:
        s.disconnect()


def test_tracer_analysis_finds_the_shaking_joint_and_frequency():
    from so101_studio.cli.trace import analyze

    hz = 200
    t = np.arange(0, 3, 1 / hz)
    goal = np.zeros((len(t), 6))
    goal[:, 0] = 10 * t  # 1번 관절이 움직인다
    meas = goal.copy()
    meas[:, 0] += 0.5 * np.sin(2 * np.pi * 30 * t)  # 30Hz로 떤다
    res = analyze(t, meas, goal)
    assert res[0]["dominant_hz"] == pytest.approx(30, abs=2) and res[0]["tremor_rms_deg"] == pytest.approx(0.35, abs=0.08)
    assert "tremor_rms_deg" not in res[1]  # 안 움직이는 관절은 판정하지 않는다


def test_shaketest_runs_in_sim_and_restores_settings(svc, monkeypatch):
    from so101_studio.cli import shaketest

    out = []
    monkeypatch.setattr(shaketest, "SPEEDS", (200.0,))  # 시험 시간을 줄인다
    moves = shaketest.run_shaketest(svc, reps=1, out=out.append, poll_mark=lambda: True)
    assert len(moves) == 4 and all(m["status"] == "ok" for m in moves)
    assert svc.driver.acceleration == CFG.servo_acceleration and svc.safety.max_step_deg == 5.0
    assert any("표시한 순간" in line for line in out) and any("가장 많이 떤" in line for line in out)
