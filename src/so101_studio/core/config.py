"""config/*.yaml 읽기 (draccus, LeRobot과 같은 방식)."""
import math
from dataclasses import dataclass, field, replace
from pathlib import Path

import draccus
import yaml

from .frames import Pose2D


def _load(cls, path: str | Path):
    """LeRobot과 같은 draccus로 읽는다. 알 수 없는 키는 DecodingError."""
    with Path(path).open(encoding="utf-8") as f:
        return draccus.load(cls, f)


@dataclass
class RobotConfig:
    calibration_id: str
    urdf: str
    port: str = ""  # PC별 값이라 robot.yaml에 없다. 보통 비어 있고 cli·GUI가 pick_port로 정해 넣는다(local.yaml의 port로 고정할 수 있다)
    control_hz: int = 50
    pid: dict = field(default_factory=lambda: {"p": 16, "i": 0, "d": 32})
    speed_pct_default: int = 30
    servo_acceleration: int = 25
    physical_limits_deg: dict = field(default_factory=dict)  # 캘리브레이션으로 잰 실제 가동 범위. 안전 한계를 넓혀도 이 범위는 넘지 않는다
    watchdog_hotkey: str = "F9"  # E-STOP 감시 프로세스의 전역 단축키 (REQ-011)
    record_hz: int = 20  # 교시 기록 주기
    record_max_s: float = 90.0  # 한 번에 기록하는 최대 시간(레퍼런스 myCobot 권장값에서 따옴)
    seg_pause_deg_s: float = 3.0  # 이 속도(°/s, 가장 빠른 관절 기준) 미만이면 멈춤 구간
    seg_fast_deg_s: float = 40.0  # 이 속도 이상이면 빠른 구간, 그 사이는 느린 구간
    seg_min_s: float = 0.5  # 이보다 짧은 구간은 이웃에 합친다
    gripper_acceleration: int = 25  # 그리퍼는 접촉 감지(명령-실측 지연)를 이 값에서 맞췄으므로 팔 관절과 따로 둔다
    joint_v_max_deg_s: float = 90
    tool_v_max_mm_s: float = 100
    path_roll_v_max_deg_s: float = 20  # follow_path 손목 회전 속도 상한(°/s). 넘으면 접근을 따로 떼어 느리게 간다
    approach_height_mm: float = 80
    home_lift_mm: float = 80  # 홈 바로 가기가 막히면 TCP를 작업대 면 위 이 높이까지 수직으로 올린 뒤 홈으로(REQ-104, 위에서부터 10mm씩 낮춰 처음 되는 높이)
    grasp_height_mm: float = 15
    table_z_mm: float = 0.0
    tip_floor_mm: float = 4.0
    self_clear_mm: float | None = None  # 손–몸 자기 접촉(11.2): 손 링크와 base·shoulder 링크(볼록 껍질) 거리가 이 값 이하면 self:<손>-<몸>으로 거부. None이면 끔(지금 기본, -inf는 JSON이 못 담아 GUI 설정 화면이 깨진다), REQ-120·121 뒤 0
    gripper_margin_mm: float = 20
    place_height_mm: float = 30
    place_clearance_mm: float = 30  # 놓을 때 벌림 끝 = 쥔 틈 + 양쪽 이만큼(최대 벌림을 넘으면 최대까지). 부딪히면 줄여 다시 계산한다(최소 10mm) (arm-software-spec 11.3)
    place_open_s: float = 1.0  # 놓을 때 벌림과 손 이동을 끝내는 시간(초). 그리퍼 속도 막대는 놓기 벌림에 쓰지 않는다 (11.3)
    bin_drop_clear_mm: float = 10  # 통 구역(결정 0067, 11.3.5): 쥔 물체 바닥이 통 벽 위 이만큼에서 그리퍼를 연다
    place_drop_mm: float = 3  # 놓을 때 낮은 턱 끝을 집을 때 높이보다 이만큼 위에 둔다: 물체 바닥이 작업 면 위 이 높이에서 놓인다 (11.3.3)
    place_release_mm: float = 6  # released_then_tilted의 A 구간: 기울이기 전에 수직으로 먼저 벌리는 틈(양쪽 합) (11.3.3)
    grasp_bias_mm: float = 0.0
    grasp_open_policy: str = "max"
    grasp_tilt_deg: float = 35.0
    grasp_tilt_mode: str = "equal_tips"  # 사용자 결정 11-13(실물 58x58x39: symmetric은 높은 턱이 9mm만 물림)
    grasp_tilt_tol_deg: float = 15.0
    grasp_max_open_mm: float = 100
    grasp_approach: str = "vertical"  # 병렬 그리퍼의 접근: vertical(6.6 수직) | auto(기울기 후보마다 턱 방향을 계산해 고른다, arm-software-spec 6.6.1·결정 0069). 단동식은 늘 vertical과 같다
    grasp_approach_min_width_mm: float = 40.0  # 6.6.1: 무는 치수 D가 이 값 이하인 면 쌍에는 β > 0 후보를 만들지 않는다(좁은 물체는 수직)
    grasp_approach_tilts_deg: list[float] = field(default_factory=lambda: [0.0, 20.0, 35.0, 50.0])  # auto의 손끝 축 기울기 β 후보. 설정 파일로만 바꾼다(set_params·프리셋 대상 아님)
    grasp_contact_tilt_max_deg: float = 20.0  # auto: 닫힘 방향 기울기 γ가 이보다 크면 후보를 버린다(시작값, M5 비교에서 고친다)
    grasp_approach_tilt_pref_deg: float = 35.0  # auto: 통과한 후보 가운데 β가 이 값에 가까운 것을 고른다
    grasp_min_contact_mm: float = 8  # 물체 높이로 집는 높이를 정할 때 턱이 물체에 닿아야 하는 최소 높이(mm). 이보다 얕게 닿아야 지나가는 물체는 거부한다
    replay_a_max_deg_s2: float = 600  # 변환 재생(mode=fitted)이 맞추는 관절 가속 한도(°/s²). 손으로 움직인 기록은 계획 이동(a_max_deg_s2)보다 훨씬 거칠어 따로 둔다
    gripper_speed_pct: float = 100  # 그리퍼만 움직이는 동작(열기·닫기·놓으며 열기)의 속도 배율 1~100. 바로 적용된다
    contact_lag_units: float = 4.0
    grip_min_close_mm: float = 5.0  # 쥠 확인(6.6): 접촉 뒤 턱 끝 벌림이 벌린 폭 - 이 값보다 넓으면 쥐지 못한 것(윗면에 얹힘)으로 보고 no_object
    grip_drop_units: float = 1.0  # 쥠 다시 확인(6.6): 놓기 직전 그리퍼 값 - 예압 목표(grip_hold)가 이보다 작으면 떨어뜨린 것(dropped). 기울여 쥔 병렬은 보지 않는다
    # 병렬 집기 감지(6.6, 결정 0078). grip_detect "lag"(단동식, 지연 판정·예압 목표) | "stall"(병렬: lo까지 밀어 멈춘 턱 폭으로 판정). 값은 실물 2-10 전 시작값
    grip_detect: str = "lag"
    grip_stall_units: float = 0.3  # 멈춤: 40ms 표본 사이 실제 값 변화가 이보다 작고
    grip_stall_lead_units: float = 2.0  # 명령이 실제보다 이만큼 넘게 닫힌 쪽인 표본이
    grip_stall_n: int = 5  # 이만큼 이어지면(약 0.2초). 끝 도착은 실제 <= lo + grip_stall_lead_units
    grip_close_margin_s: float = 3.0  # 시간 초과: 닫기 시작부터 경로 시간 + 이 값
    grip_empty_mm: float = 5.0  # 멈춘 턱 폭이 이 이하면 빈손(empty)
    grip_width_in_mm: float = 20.0  # 물체 폭 W − 이 값 이상이면 쥔 것(아래면 short)
    grip_width_out_mm: float = 15.0  # W + 이 값보다 넓으면 윗면에 얹힘(on_top)
    gripper_squeeze_torque: int = 300
    gripper_hold_torque: int = 200  # 들고 옮기는 동안의 조임 한계(RAM Torque_Limit). 그리퍼 Overload_Torque 25% 아래로 둔다 (결정 0033)
    grip_preload_units: float = 2  # 접촉하면 그리퍼 목표를 지금 위치에서 이만큼 더 닫힌 쪽으로 둔다(명령이 실제보다 많이 닫혀 계속 미는 것을 없앤다)
    gripper_load_warn_pct: float = 60  # 그리퍼 부하가 이 값을 gripper_load_s 넘게 넘으면 조임을 멈추고 WARN, 1초 더 이어지면 열고 fault. 실측 전 시작값
    gripper_load_s: float = 1.0
    gripper_open: float = 60
    # 막힘·접촉 감지(결정 0059): 관절마다 추종 오차 |마지막 명령 - 실제|(°)가 문턱을 연속 2번(상태 루프 10Hz) 넘으면 멈춘다. accel = 궤적 앞뒤 0.2초, cruise = 정속. 잠정값: 실물 30% 정상 동작 92개의 최대 x 1.3(11-13), 100% 기록이 모이면 다시 정한다
    # 정속 오차는 30%에서도 줄지 않았다(실물 2~12°): 속도 비율로 줄이지 않는다
    blocked_empty_accel_deg: float = 10.0  # 실물 최대 7.74
    blocked_empty_cruise_deg: float = 15.5  # 실물 최대 11.76
    blocked_held_accel_deg: float = 8.0  # 쥔 채 이동(실물 최대 3.26, 표본 6개뿐이라 잠정 8 유지)
    blocked_held_cruise_deg: float = 9.0  # 실물 최대 6.63
    blocked_grip_units: float = 10.0  # 그리퍼 닫기(집기 밖): 실제 - 명령이 이 값(그리퍼 눈금)을 넘으면 접촉. 집기의 contact_lag_units(4)가 먼저 걸리도록 더 크게
    sim_blocked: dict = field(default_factory=dict)  # MuJoCo 시뮬레이션(드라이버 physical_objects)일 때 blocked_* 문턱을 이 값으로 덮는다: 액추에이터 추종 오차가 실물 서보보다 훨씬 작아 실물 문턱으로는 막힘 감지가 꺼진 것과 같다
    gripper: str = "single_jaw"  # 그리퍼 종류: single_jaw | parallel. 이 기본값은 robot.yaml 값만 쓴 단동식이고, 설정 파일 기본은 robot.yaml의 parallel(REQ-098). 세부 값은 config/grippers/<종류>.yaml이 robot.yaml 위에 겹쳐진다 (결정 0043)
    gripper_tip_offset_mm: float = 0.0  # 병렬 그리퍼: TCP(두 턱 중앙)에서 턱 끝까지 도구 축 방향 거리. 실물 몫(자리만)
    gripper_width_mm: list[list[float]] = field(default_factory=lambda: [[0, 0], [100, 90]])
    a_max_deg_s2: float = 120
    trajectory_profile: str = "quintic"
    joint_jerk_max_deg_s3: float = 300
    tool_a_max_mm_s2: float = 500
    tool_jerk_max_mm_s3: float = 3000
    joint_offsets_deg: dict[str, float] = field(default_factory=dict)
    display_offsets_deg: dict[str, float] = field(default_factory=dict)  # 3D 표시에만 더하는 관절 보정(도). IK·집기·MuJoCo는 그대로. 실물 조립이 URDF와 다를 때 3D를 실물에 맞춘다
    joint_limits_deg: dict[str, list[float]] = field(default_factory=dict)
    hardware: dict = field(default_factory=dict)  # 실물 팔(ArmDriver)에만 걸리는 값(RobotConfig 필드 이름: 값). for_hardware()가 덮는다. 시뮬레이션(MuJoCo·가상 팔·초음파 벤치마크)에는 걸리지 않는다
    poses: dict[str, list[float]] = field(default_factory=dict)
    arm_name: str = ""  # 고른 팔 파일 이름(config/arms/<이름>.yaml). 비어 있으면 팔 파일 없이 robot.yaml만 읽은 것 (decisions/0027)
    board_serial: str = ""  # 이 팔의 USB 시리얼 보드 시리얼 번호
    measured_on: str = ""  # 팔별 값을 잰 날짜
    calibration_id_by_gripper: dict = field(default_factory=dict)  # 그리퍼 종류 -> 캘리브레이션 id(arm-software-spec 7.1 그리퍼별 캘리브레이션, REQ-107). load_robot이 calibration_id를 바꾼다
    calibration_checked: dict = field(default_factory=dict)  # so101 calibrate --verify-zero가 쓴 {<id>: {date, sha256}}(옛 형식 {date, sha256}은 팔 파일 calibration_id의 기록). 캘리브레이션 파일과 맞지 않으면 움직이는 명령은 locked (decisions/0029)

    def episode_start(self) -> list[float]:
        """MuJoCo 에피소드(드라이버 시작·세계 다시 짓기·수집·정책 실행)와 초음파 벤치마크 가상 팔의 시작 자세: poses.episode_start, 없으면 home.
        병렬은 home이 손목 90°라(REQ-103, 결정 피드백 F1) 옛 home(wrist_roll 0)을 episode_start로 둔다: ACT v2·비교 실험 숫자가 그 자세에서 시작했다."""
        return self.poses.get("episode_start") or self.poses["home"]


class ArmSelectionError(Exception):
    """팔을 하나로 고르지 못했다. candidates에 후보 팔 이름이 들어 있다."""

    def __init__(self, message: str, candidates: list[str] | None = None):
        super().__init__(message)
        self.candidates = candidates or []


@dataclass
class WorkspaceConfig:
    table_mm: dict
    robot_base_in_table: dict
    drop_zones: dict = field(default_factory=dict)
    safety_margin_mm: float = 10
    reach_mm: dict = field(default_factory=lambda: {"min": 90.0, "max": 250.0})
    candidate_reach_margin_mm: float = 60.0  # 확인(CHECK) 전 레이더 후보를 고를 때 reach_mm 최대에 더하는 여유. 레이더 위치 오차 90%값 (REQ-065). 집는 범위는 넓히지 않는다
    drop_zone_ignore_radius_mm: float = 75.0  # 초음파가 배출 구역 둘레 이 반경 안의 후보를 무시한다. 구역 표시(80x80, 반 대각선 약 57mm) + 레이더 오차 여유 (REQ-045)

    @property
    def base(self) -> Pose2D:
        return Pose2D(**self.robot_base_in_table)

    def ignore_zones(self) -> list[tuple[float, float, float]]:
        """모든 배출 구역의 (x, y, 반경 mm). 놓은 물체가 다음 스캔에서 다시 후보가 되어 집히지 않게 인식 소스(ignore_zones)에 넘긴다.
        사각형 구역은 사각형 전체를 덮는 반경(반 대각선) + safety_margin_mm (11.3.5), 통은 여기에 벽 높이(wall_mm)를 더한다(레이더가 벽을 물체로 볼 수 있다), 점 구역은 drop_zone_ignore_radius_mm."""
        return [(float(z["x_mm"]), float(z["y_mm"]),
                 math.hypot(z["w_mm"] / 2.0, z["h_mm"] / 2.0) + float(z.get("wall_mm", 0.0)) + float(self.safety_margin_mm) if "w_mm" in z and "h_mm" in z else float(self.drop_zone_ignore_radius_mm))
                for z in self.drop_zones.values()]

    def zone_slots(self, name: str, step_mm: float | None = None) -> list[tuple[float, float]] | None:
        """사각형 배출 구역(`{x_mm, y_mm, w_mm, h_mm, slot_mm}`)의 칸 가운데, 로봇 원점에 가까운 순서 (arm-software-spec 11.3.5). 칸은 사각형 가운데를 중심으로 slot_mm 간격 격자이고
        집기 범위(reach_mm)와 판(table_mm) 밖의 칸은 뺀다. 옛 점 형식(x_mm·y_mm만)과 통(type: bin, 결정 0067)이면 None. step_mm를 주면 칸 간격 대신 그 간격의 촘촘한 후보(칸이 물체보다 좁을 때)."""
        z = self.drop_zones[name]
        if z.get("type") == "bin" or not all(k in z for k in ("w_mm", "h_mm", "slot_mm")):
            return None
        s = float(step_mm or z["slot_mm"])
        nx, ny = int(z["w_mm"] // s) + 1, int(z["h_mm"] // s) + 1
        b = self.base
        pts = [(float(z["x_mm"]) + (i - (nx - 1) / 2) * s, float(z["y_mm"]) + (j - (ny - 1) / 2) * s) for i in range(nx) for j in range(ny)]
        pts = [p for p in pts if self.reach_mm["min"] <= math.hypot(p[0] - b.x_mm, p[1] - b.y_mm) <= self.reach_mm["max"]
               and 0.0 <= p[0] <= float(self.table_mm["x"]) and 0.0 <= p[1] <= float(self.table_mm["y"])]  # 판 밖 칸은 뺀다(11.3.5, 결정 0067)
        return sorted(pts, key=lambda p: math.hypot(p[0] - b.x_mm, p[1] - b.y_mm))

    @property
    def pick_reach_mm(self) -> dict:
        """집기 범위: 로봇 원점에서 손끝을 수직 아래로 내려 집을 수 있는 반경 {min, max}. 작업 실행과 물체 판정(task/policy.reachable, pick_and_place의 범위 검사)이 쓴다.
        손끝 방향이 자유로운 직접 조작·조그의 움직임 범위와는 다르다(ArmService.reach_ranges). 파일의 키 이름은 호환 때문에 reach_mm다."""
        return self.reach_mm


@dataclass
class DemoObjects:
    """config/demo_objects.yaml (결정 0090, arm-software-spec 11.3.6). objects 항목: id, width_mm, length_mm, height_mm, slot{x_mm, y_mm, yaw_deg}."""
    demo_objects: bool = False
    match: dict = field(default_factory=dict)  # chord_tol_mm, ambiguous_mm, angle_step_deg
    objects: list[dict] = field(default_factory=list)
    pick_x_max_mm: float | None = None  # 작업대 x가 이보다 큰 후보는 DECIDE에서 고르지 않는다. None이면 제한 없음

    def ignore_zones(self, safety_margin_mm: float) -> list[tuple[float, float, float]]:
        """자리마다 원 (x, y, 반경 = 몸체 반 대각선 + safety_margin_mm): 놓은 물체를 다시 후보로 보지 않게."""
        return [(float(o["slot"]["x_mm"]), float(o["slot"]["y_mm"]), math.hypot(o["width_mm"], o["length_mm"]) / 2.0 + safety_margin_mm)
                for o in self.objects]


def load_demo_objects(path: str | Path = "config/demo_objects.yaml") -> DemoObjects | None:
    """시연 목록. 파일이 없거나 demo_objects: off면 None(지금 동작)."""
    if not Path(path).exists():
        return None
    demo = _load(DemoObjects, path)
    return demo if demo.demo_objects else None


def _read_yaml(path: Path) -> dict:
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or {}) if path.exists() else {}


def arm_files(arms_dir: Path) -> dict[str, Path]:
    """config/arms/*.yaml. 이름이 _로 시작하는 파일(_template)은 팔이 아니다."""
    return {p.stem: p for p in sorted(arms_dir.glob("*.yaml")) if not p.stem.startswith("_")} if arms_dir.is_dir() else {}


def resolve_arm(arms_dir: Path, local: dict, arm: str | None = None, serials=()) -> tuple[str | None, str]:
    """팔 고르기 (decisions/0027): 인자 -> local.yaml의 arm -> 연결된 보드 시리얼 -> 팔 파일이 하나뿐이면 그것.
    (이름, 고른 이유)를 돌려준다. 팔 파일이 없으면 (None, ...). 못 고르면 ArmSelectionError."""
    files = arm_files(arms_dir)
    for name, why in ((arm, "--arm 옵션"), (local.get("arm"), "local.yaml의 arm")):
        if name:
            if name not in files:
                raise ArmSelectionError(f"팔 파일이 없다: {name} (있는 팔: {sorted(files) or '없음'})", sorted(files))
            return name, why
    if not files:
        return None, "팔 파일 없음"
    serials = {str(x) for x in serials if x}
    if serials:
        hit = [n for n, p in files.items() if str(_read_yaml(p).get("board_serial", "")) in serials]
        if len(hit) == 1:
            return hit[0], "연결된 보드 시리얼이 같은 팔 파일"
        if len(hit) > 1:
            raise ArmSelectionError(f"보드 시리얼이 같은 팔 파일이 여럿이다: {hit}. --arm으로 고른다", hit)
    if len(files) == 1:
        return next(iter(files)), "팔 파일이 하나뿐"
    raise ArmSelectionError(f"팔을 고르지 못했다. --arm <이름>이나 config/local.yaml의 arm으로 고른다 (있는 팔: {sorted(files)})", sorted(files))


GRIPPER_TYPES = ("single_jaw", "parallel")


def _local_default(robot_path: Path) -> Path:
    """robot.yaml 옆 local.yaml(PC별 값). 시험은 tests/conftest.py가 이 함수를 바꿔 그 PC의 실물 local.yaml을 읽지 않는다(REQ-130)."""
    return robot_path.parent / "local.yaml"


def load_robot_ex(path: str | Path = "config/robot.yaml", arm: str | None = None, serials=(), arms_dir: str | Path | None = None,
                  local_path: str | Path | None = None, gripper: str | None = None) -> tuple[RobotConfig, dict]:
    """robot.yaml <- config/arms/<팔>.yaml <- config/grippers/<종류>.yaml <- config/local.yaml 순서로 겹쳐 읽는다(뒤가 앞을 덮고, 키 단위로 통째로 바꾼다).
    arms 폴더와 local.yaml은 robot.yaml 옆에서 찾는다. 둘 다 없으면 robot.yaml만 읽는다(예전과 같다).
    gripper를 주면 그리퍼 종류만 local.yaml보다 앞서 이것으로 고른다(시험·벤치마크용).
    (설정, {"arm": 이름|None, "reason": 이유, "files": [읽은 파일], "gripper_from": 그리퍼를 고른 곳})."""
    path = Path(path)
    arms_dir = Path(arms_dir) if arms_dir else path.parent / "arms"
    local_path = Path(local_path) if local_path else _local_default(path)
    local = _read_yaml(local_path)
    name, reason = resolve_arm(arms_dir, local, arm, serials)
    merged = _read_yaml(path)
    files = [str(path)]
    arm_yaml = _read_yaml(arm_files(arms_dir)[name]) if name else {}
    sources = (("인자", gripper), ("local.yaml", local.get("gripper")), ("팔 파일", arm_yaml.get("gripper")), ("robot.yaml", merged.get("gripper")))
    gfrom, gtype = next(((k, v) for k, v in sources if v), ("기본값", "single_jaw"))
    if gtype not in GRIPPER_TYPES:
        raise ValueError(f"알 수 없는 그리퍼 종류: {gtype} (있는 종류: {list(GRIPPER_TYPES)})")
    gfile = path.parent / "grippers" / f"{gtype}.yaml"
    if name:
        merged |= arm_yaml
        files.append(str(arm_files(arms_dir)[name]))
        merged["arm_name"] = name
    if gfile.exists():  # 순서: robot.yaml <- 팔 <- 그리퍼 <- local. 팔 파일의 폭 표·조임 값은 단동식을 잰 것이라 다른 그리퍼 종류에서는 그리퍼 파일이 이긴다
        merged |= _read_yaml(gfile)
        files.append(str(gfile))
    merged["gripper"] = gtype
    checked = merged.get("calibration_checked") or {}
    if "sha256" in checked:  # 옛 형식 {date, sha256}: 팔 파일 calibration_id의 기록으로 읽는다(7.1)
        merged["calibration_checked"] = {str(merged.get("calibration_id", "")): checked}
    by = merged.get("calibration_id_by_gripper") or {}
    if by.get(gtype):  # 그리퍼를 정한 뒤 calibration_id를 그 그리퍼 파일로. 이 뒤로는 모든 곳이 cfg.calibration_id만 본다
        merged["calibration_id"] = by[gtype]
    if local_path.exists():
        files.append(str(local_path))
    merged |= {k: v for k, v in local.items() if k != "arm"}
    return draccus.decode(RobotConfig, merged), {"arm": name, "reason": reason, "files": files, "local": local, "gripper_from": gfrom}


def load_robot(path: str | Path = "config/robot.yaml", arm: str | None = None, serials=(), arms_dir: str | Path | None = None,
               local_path: str | Path | None = None, gripper: str | None = None) -> RobotConfig:
    return load_robot_ex(path, arm, serials, arms_dir, local_path, gripper)[0]


def for_hardware(cfg: RobotConfig) -> RobotConfig:
    """실물 팔에 쓸 설정: cfg.hardware의 값(손목 영점 보정의 offset·한계·자세, 12-03)을 덮어 쓴다. 시뮬레이션에는 서보 이음매가 없어 덮지 않는다.
    실물 ArmDriver를 만드는 곳(cli.make_driver)과 실물을 쓰는 서비스·GUI가 부른다. 여러 번 불러도 같다."""
    return replace(cfg, **cfg.hardware) if cfg.hardware else cfg


def load_workspace(path: str | Path = "config/workspace.yaml") -> WorkspaceConfig:
    return _load(WorkspaceConfig, path)
