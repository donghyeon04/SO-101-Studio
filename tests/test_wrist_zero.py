"""손목 영점 소프트웨어 보정(2026-12-03, 사용자 결정): 그리퍼가 J5 혼에 180° 돌아 끼워져 실물 ≈ URDF = 모터 + 180이다.
실물 전용 값(offset -180·한계 11.2~348.8·home 등 wrist_roll 90)은 팔 파일 hardware 절에 있고 for_hardware()가 실물에만 덮는다.
시뮬레이션(MuJoCo·가상 팔·초음파 벤치마크)에는 서보 이음매가 없어 예전 값 그대로다."""
import pytest

from so101_studio.arm.kinematics import Kinematics
from so101_studio.arm.sim_driver import SimDriver
from so101_studio.arm.trajectory import max_roll_rate
from so101_studio.core.config import for_hardware, load_robot, load_workspace
from so101_studio.core.types import DetectedObject, JointState, ToolPose
from so101_studio.service.arm_service import ArmService

MOTOR_LIMIT = 169.8  # 서보 EEPROM 범위(모터, 캘리브레이션 파일)
SIM = load_robot("config/robot.yaml")
HW = for_hardware(SIM)


@pytest.mark.parametrize("gripper", ["parallel", "single_jaw"])
def test_simulation_keeps_the_old_wrist_values(gripper):
    cfg = load_robot("config/robot.yaml", gripper=gripper)
    assert cfg.joint_offsets_deg == {} and not cfg.display_offsets_deg
    assert cfg.joint_limits_deg["wrist_roll"] == [-168.8, 168.8] and cfg.physical_limits_deg["wrist_roll"] == [-169.8, 169.8]
    assert all(cfg.poses[n][4] == 0 for n in ("home", "park", "radar_clear")) and cfg.episode_start()[4] == 0  # ACT v2·비교 실험 숫자가 이 자세에서 시작했다


def test_hardware_offset_and_limits_put_the_motor_range_inside_the_model_range():
    off = HW.joint_offsets_deg["wrist_roll"]
    assert off == -180 and for_hardware(HW) == HW  # 여러 번 불러도 같다
    assert HW.physical_limits_deg["wrist_roll"] == pytest.approx([-MOTOR_LIMIT - off, MOTOR_LIMIT - off], abs=0.01)
    assert HW.joint_limits_deg["wrist_roll"] == pytest.approx([-MOTOR_LIMIT - off + 1, MOTOR_LIMIT - off - 1], abs=0.01)  # 1° 안쪽
    assert {k: v for k, v in HW.joint_limits_deg.items() if k != "wrist_roll"} == {k: v for k, v in SIM.joint_limits_deg.items() if k != "wrist_roll"}


def test_hardware_rest_poses_are_inside_the_servo_range_and_sensor_up():
    lo, hi = HW.joint_limits_deg["wrist_roll"]
    for name in ("home", "park", "radar_clear"):
        assert lo <= HW.poses[name][4] <= hi and HW.poses[name][4] == 90, name  # 모델 +90 = 센서 위(실물 모터 -90)


def test_ik_wraps_the_roll_into_the_servo_range_and_refuses_only_at_the_seam():
    """yaw가 서보 이음매(모델 wrist_roll 0·360)에서 멀면 풀리고 한계 안이다. 이음매 위(roll 0)는 못 푼다."""
    kin = Kinematics(HW.urdf, load_workspace().base, HW.joint_limits_deg)
    seed = JointState(*HW.poses["home"][:5], 0)
    lo, hi = HW.joint_limits_deg["wrist_roll"]
    for yaw in (-150, -90, -45, 0, 45, 120, 180):  # (213, 200)에서 roll = yaw - 90 (mod 360)
        q = kin.ik(ToolPose(213, 200, 40, yaw), seed)
        assert q is not None and lo <= q.wrist_roll <= hi, yaw
    assert kin.ik(ToolPose(213, 200, 40, 90), seed) is None  # roll 0: 서보 이음매 위


def make_svc(cfg, tmp_path, start):
    svc = ArmService(SimDriver(start), cfg, load_workspace(), speed_pct=100, log_root=str(tmp_path))
    ok, msg = svc.connect()
    assert ok, msg
    return svc


def test_pick_at_the_seam_uses_the_opposite_jaw_direction(tmp_path):
    """물체 yaw가 이음매 위(roll 0)면 같은 파지의 +180° 방향으로 집는다(ARM-PICK-YAW-ALT, 이유 ik_fail)."""
    svc = make_svc(HW, tmp_path, HW.poses["home"])
    try:
        r = svc.skills.pick(DetectedObject("o", 213, 200, 0.0, 40, 80, 1, "manual", 40))
        assert r.status in ("ok", "no_object"), r  # 가상 팔에는 물체가 없어 끝까지 닫힐 수 있다
        assert svc.skills.last_pick_info["yaw_alt"] is True
        lo, hi = HW.joint_limits_deg["wrist_roll"]
        assert lo <= svc.driver.read_joints().wrist_roll <= hi
    finally:
        svc.disconnect()


def test_home_works_from_just_outside_the_soft_limit(tmp_path):
    """실물 손목이 한계 1° 안쪽 띠(10.2~11.2, 서보 끝 근처)에 멈춰 있어도 home은 허용된다(한계 안쪽으로 돌아오는 움직임)."""
    start = [*HW.poses["home"][:4], 10.9, 3]
    svc = make_svc(HW, tmp_path, start)
    try:
        assert svc.driver.read_joints().wrist_roll == pytest.approx(10.9)
        r = svc.home()
        assert r.status == "ok", r
        assert svc.driver.read_joints().wrist_roll == pytest.approx(90, abs=0.5)
    finally:
        svc.disconnect()


@pytest.mark.parametrize("gripper, expect_alt", [("parallel", True), ("single_jaw", False)])
def test_parallel_pick_takes_the_yaw_that_turns_the_wrist_less(tmp_path, gripper, expect_alt):
    """병렬 턱은 180° 대칭: home(roll 90)에서 yaw 10은 roll 280(190° 회전)이라 yaw -170(roll 100, 10° 회전)으로 집는다. 단동식은 그대로(턱 방향이 다르다)."""
    cfg = for_hardware(load_robot("config/robot.yaml", gripper=gripper))
    svc = make_svc(cfg, tmp_path, cfg.poses["home"])
    ev = []
    svc.ctl.on_event = lambda kind, level, code, data: ev.append((code, data))
    try:
        svc.skills.pick(DetectedObject("o", 213, 200, -80.0, 40, 80, 1, "manual", 40))  # 물체 각도 + 90 = 턱 yaw 10
        alts = [d for c, d in ev if c == "ARM-PICK-YAW-ALT"]
        assert bool(alts) is expect_alt and bool(svc.skills.last_pick_info["yaw_alt"]) is expect_alt
        if expect_alt:
            assert alts[0]["reason"] == "less_wrist_turn" and alts[0]["yaw_deg"] == pytest.approx(-170.0)
    finally:
        svc.disconnect()


def test_follow_path_entry_keeps_the_wrist_roll_rate_under_the_cap(tmp_path):
    """12-04 실물 CHECK: 접근 직선이 손목을 40°/s 넘게 돌려 wrist_roll이 14~16° 뒤처져 막혔다(문턱 15.5°). 접근을 따로 떼어 손목 속도를 path_roll_v_max_deg_s 이하로 한다. 문턱은 그대로."""
    cfg = for_hardware(load_robot("config/robot.yaml", gripper="parallel"))
    svc = ArmService(SimDriver([24.5, -48.1, 43.2, 95.1, 163.3, 3.0]), cfg, load_workspace(), speed_pct=30, log_root=str(tmp_path))
    assert svc.connect()[0]
    svc.set_sensor_offset({"x": 0.0, "y": 66.5, "z": 92.0})
    try:
        pre, runs, fail, why = svc._plan_path([(137.1, 145.2), (141.2, 115.8)], 55, 30.0, 90.0)
        assert fail is None, why
        assert len(pre) == 1 and len(runs) == 1  # 접근 + 검사 경로로 나뉜다
        assert max_roll_rate(pre[0]) <= cfg.path_roll_v_max_deg_s * 1.05
        # 손목이 거의 안 도는 경로는 예전처럼 한 궤적으로 이어서 간다
        pre, runs, fail, why = svc._plan_path([(137.1, 145.2), (141.2, 115.8)], 55, 30.0, -90.0)
        assert fail is None and pre == [] and len(runs) == 1
    finally:
        svc.disconnect()


@pytest.mark.parametrize("yaw", [90.0, 45.0, 0.0, -90.0])
def test_follow_path_entry_by_goto_also_keeps_the_wrist_roll_rate_low(tmp_path, yaw):
    """12-04 실물 두 번째 막힘: 접근이 plan_goto의 직선(단일 궤적)이라 손목이 64°/s까지 돌았다. 직선은 20°/s 이하로 줄이고, 그래도 느리면 관절 이동(30%에서 27°/s)과 견줘 짧은 쪽을 쓴다."""
    cfg = for_hardware(load_robot("config/robot.yaml", gripper="parallel"))
    svc = ArmService(SimDriver([-2.5, 11.1, -7.1, 90.8, 92.4, 3.0]), cfg, load_workspace(), speed_pct=30, log_root=str(tmp_path))
    assert svc.connect()[0]
    svc.set_sensor_offset({"x": 0.0, "y": 66.5, "z": 92.0})
    try:
        pre, _runs, fail, why = svc._plan_path([(131.0, 175.7), (141.4, 176.6), (144.8, 177.5)], 55, 30.0, yaw)
        assert fail is None, why
        joint_cap = cfg.joint_v_max_deg_s * 0.30
        assert all(max_roll_rate(t) <= joint_cap * 1.05 for t in pre), [max_roll_rate(t) for t in pre]
    finally:
        svc.disconnect()


def test_pick_opens_the_gripper_fully_even_when_the_object_size_is_known(tmp_path):
    """12-04 사용자 지시: 폭·높이를 알아도 집기 전에는 늘 최대로 벌린다(CHECK 폭 오차 19.9 vs 실제 40으로 좁게 벌리면 위치가 조금만 달라도 못 집는다)."""
    cfg = for_hardware(load_robot("config/robot.yaml", gripper="parallel"))
    svc = make_svc(cfg, tmp_path, cfg.poses["home"])
    sk = svc.skills
    try:
        o = DetectedObject("o", 213, 200, -80.0, 19.9, 80, 1, "manual", 23.4)
        plan = sk._plan_pick(o, 10.0, (1.0, 0.0), False)
        assert not hasattr(plan, "status"), plan
        assert plan.gap0 == cfg.grasp_max_open_mm and plan.v0 == pytest.approx(sk.gripper_for_width(cfg.grasp_max_open_mm))
    finally:
        svc.disconnect()
