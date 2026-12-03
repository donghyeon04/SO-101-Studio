"""MuJoCo 모델 읽기 (arm-software-spec 13.1·13.4, 결정 0053, M1).

menagerie `robotstudio_so101`(assets/mujoco/so101/so101.xml, 원본 그대로)을 MjSpec으로 읽어 작업대·장면 부품·물체를 더하고, 턱 충돌 geom의 접촉값과 전역 옵션을 정한 `MjModel`을 만든다.
월드 좌표는 URDF `base_link` 프레임(m)이라 우리 기구학 모델 좌표와 같다. 좌표 변환 두 함수와 관절 대응표 `JOINT_MAP`은 이 파일의 상수·공개 함수다.
`kinematics.py`·`collision.py`·`scene3d.py` 안의 같은 계산은 바꾸지 않는다: tests/test_mujoco_model.py가 두 경로가 같은지 확인한다."""
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core import frames
from .kinematics import PAN_AXIS_X_MM, VALUE_TO_Q

MODEL_XML = Path(__file__).resolve().parents[3] / "assets" / "mujoco" / "so101" / "so101.xml"

# 우리 관절 -> (MuJoCo 관절 이름, 부호, 오프셋 도). MuJoCo 각도(도) = 부호 * 우리 각도 + 오프셋. 값은 menagerie 관절 이름과 tests/test_mujoco_model.py(gripper_frame 위치 대조)로 정했다.
# 그리퍼는 우리 값 v가 아니라 관절각 q = VALUE_TO_Q[0] + VALUE_TO_Q[1]*v(도)에 같은 식을 적용한다(`gripper_value_to_deg`).
JOINT_MAP = {
    "shoulder_pan": ("shoulder_pan", 1.0, 0.0),
    "shoulder_lift": ("shoulder_lift", 1.0, 0.0),
    "elbow_flex": ("elbow_flex", 1.0, 0.0),
    "wrist_flex": ("wrist_flex", 1.0, 0.0),
    "wrist_roll": ("wrist_roll", 1.0, 0.0),
    "gripper": ("gripper", 1.0, 0.0),
}

# gripper_frame site: 우리 URDF gripper_frame_joint의 origin을 그대로 (gripper_link 좌표, m / rpy (0, pi, 0) = y축으로 180°)
GRIPPER_FRAME_POS = (-0.0079, -0.000218121, -0.0981274)
GRIPPER_FRAME_QUAT = (0.0, 0.0, 1.0, 0.0)  # (w, x, y, z)

# 받침 충돌 geom: 원본 menagerie base body에는 충돌 geom이 없다(전부 visual). 경계 상자(base 프레임 = URDF base_link, m)로 더한다.
# 결정 0067·0077(H-2·H-3): 옛 받침(base_so101_v2)은 새 J1 받침(assets/assets/base_mount_h0.stl, J1 모터 밑면 z 24mm 아래)으로 바꾼다.
# base_box는 그 위 URDF 받침 링크 메쉬(모터 홀더·J1 모터·전원판)만 덮어 결정 0077에도 그대로다(받침 메쉬는 base_mount_box).
BASE_BOX_POS = (0.0124, 0.0, 0.0470)  # 모터 홀더·J1 모터·전원판 메쉬의 경계(z 23.7~70.2mm)
BASE_BOX_HALF = (0.0434, 0.0256, 0.0232)
BASE_MOUNT_STL = Path(__file__).resolve().parents[3] / "assets" / "assets" / "base_mount_h0.stl"  # base_link 좌표 m(URDF와 같은 파일)

# 장면 부품이 붙는 URDF 링크 -> MJCF body 이름
LINK_BODY = {
    "base_link": "base", "shoulder_link": "shoulder", "upper_arm_link": "upper_arm", "lower_arm_link": "lower_arm",
    "wrist_link": "wrist", "gripper_link": "gripper", "moving_jaw_so101_v1_link": "moving_jaw_so101_v1",
}
JAW_BODIES = {"jaw_fixed": "gripper", "jaw_moving": "moving_jaw_so101_v1"}  # 접촉 보고의 역할 이름 -> body
JAW_CONDIM = 4
JAW_FRICTION = (1.0, 0.02, 0.001)
DEFAULT_OBJECT_HEIGHT_MM = 40.0
TABLE_FRICTION = (1.0, 0.005, 0.0001)
PLATE_T_MM = 2.0  # 결정 0067 판 두께(윗면이 작업 면, table_z_mm)
PROFILES_Y_MM = {"arm": (-40.0, 40.0), "radar": (335.0, 415.0)}  # 40×80 프로파일 둘(작업대 y, 판 x 전체 길이)
PROFILE_Z_MM = (-42.0, -2.0)  # 판 바로 아래. 그 아래 책상 평면


@dataclass
class SimObject:
    """MuJoCo 월드에 놓는 상자 물체 (작업대 좌표 mm, 높이는 상자 바닥에서 위)."""
    name: str
    x_mm: float
    y_mm: float
    angle_deg: float = 0.0
    width_mm: float = 30.0
    length_mm: float = 100.0
    height_mm: float = 0.0  # 0 = 모름: 상자 높이 DEFAULT_OBJECT_HEIGHT_MM
    mass_g: float = 30.0


def gripper_value_to_deg(v: float) -> float:
    """우리 그리퍼 값(0~100) -> URDF/MuJoCo 그리퍼 관절각(도)."""
    return VALUE_TO_Q[0] + VALUE_TO_Q[1] * v


def table_to_model_mm(x_mm: float, y_mm: float, h_mm: float, base: frames.Pose2D, table_z_mm: float) -> tuple[float, float, float]:
    """작업대 점(작업 면 위 높이 h) -> 모델(base_link) 좌표 mm. frames.table_to_robot로 pan 축 원점의 로봇 좌표로 바꾸고 x에 PAN_AXIS_X_MM를 더하고 z = table_z + h."""
    xr, yr = frames.table_to_robot(x_mm, y_mm, base)
    return xr + PAN_AXIS_X_MM, yr, table_z_mm + h_mm


def model_to_table_mm(x_mm: float, y_mm: float, z_mm: float, base: frames.Pose2D, table_z_mm: float) -> tuple[float, float, float]:
    """table_to_model_mm의 역: 모델 좌표 mm -> (작업대 x, y, 작업 면 위 높이)."""
    x, y = frames.robot_to_table(x_mm - PAN_AXIS_X_MM, y_mm, base)
    return x, y, z_mm - table_z_mm


def _quat_z(deg: float) -> np.ndarray:
    h = math.radians(deg) / 2.0
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)])


def _mat_quat(R: np.ndarray) -> np.ndarray:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


TOP_CAM_H_MM = 550.0  # 판 면 위(결정 0058의 50~60cm)
WRIST_CAMS = {  # 손 -> (pos m, quat 또는 None(바라보는 점으로 계산), 바라보는 점 m, fovy). gripper body 좌표(mujoco-spec 13.10.4)
    "parallel": ((0.0, 0.055, -0.075), None, (0.0, 0.0, -0.140), 75.0),
    "single_jaw": ((-0.00296, 0.05436, -0.05310), (0.958280, -0.285792, -0.001556, 0.004547), None, 61.0),  # 원본 so101.xml wrist_cam 그대로
}


def _add_cameras(spec, gripper, hand: str, base, table_z_mm: float, table_mm: dict | None) -> None:
    """시점 카메라(13.10.4): `wrist`(gripper body, 화면 가로 = 벌림 축 x)와 `top`(판 중심 위 550mm, 아래를 보고 영상 위쪽 = 작업대 +y). 물리 영향 없음.
    table_mm({x, y})가 없으면 top은 넣지 않는다(드라이버는 늘 workspace의 table_mm을 넘긴다)."""
    pos, quat, look, fovy = WRIST_CAMS.get(hand, WRIST_CAMS["single_jaw"])
    if quat is None:
        z = np.subtract(pos, look)
        z /= np.linalg.norm(z)  # 카메라는 -z를 본다
        x = np.array([1.0, 0.0, 0.0])
        quat = _mat_quat(np.column_stack([x, np.cross(z, x), z]))
    gripper.add_camera(name="wrist", pos=list(pos), quat=list(quat), fovy=fovy)
    if table_mm:
        tx, ty = float(table_mm["x"]), float(table_mm["y"])
        p = np.array(table_to_model_mm(tx / 2, ty / 2, TOP_CAM_H_MM, base, table_z_mm)) / 1000.0
        half = max(ty / 2, tx / 2 * 240 / 320) * 1.05  # 320×240(4:3)에 판 전체 + 5% 여유
        spec.worldbody.add_camera(name="top", pos=p.tolist(), quat=list(_mat_quat(_rotz(-base.yaw_deg))), fovy=2 * math.degrees(math.atan(half / TOP_CAM_H_MM)))


def load_model(scene=None, objects=(), *, base: frames.Pose2D, table_z_mm: float, joint_limits: dict | None = None, parallel_hand: bool = False, hand: str = "single_jaw", gripper_width_mm=None,
               table_mm: dict | None = None):
    """(MjModel, warnings)를 만든다. joint_limits(팔 파일의 physical_limits_deg)가 있으면 관절 range와 액추에이터 ctrlrange를 그 값으로 넓힌다(13.4). 없으면 원본 range를 쓰고 warnings에 ("SIM-JOINT-RANGE-DEFAULT", {})를 담는다. warnings 항목은 (코드, 데이터)이고 높이 0 물체마다 ("SIM-OBJECT-HEIGHT-DEFAULT", {"object", "height_mm"})도 담긴다.
    모델: 원본 so101.xml + 받침 상자 + gripper_frame site + 작업대 평면 + 장면 부품 + 물체, 턱 충돌 geom 접촉값(condim 4, 마찰), 전역 옵션(타원 원뿔, impratio 10, implicitfast, timestep 2ms).
    scene는 core.scene.Scene 또는 None, objects는 SimObject 목록(이름이 서로 달라야 한다). `mujoco`가 없으면 ImportError.
    hand="parallel"이면 단동식 손을 로보나인 병렬 손으로 바꾼다(M4b, mujoco_hand.py): 관절 gripper는 slide(m), gripper_width_mm [[값, 폭mm], …]로 값↔이동을 정한다. 이때 parallel_hand도 켜진다.
    손목 초음파 부품(WRIST_PARTS)과 `wrist_sonar` site는 병렬 그리퍼의 gripper_link 좌표라서 parallel_hand=True일 때만 붙인다(MuJoCo 손은 아직 단동식뿐이라 기본은 `SIM-PART-SKIPPED` 경고와 함께 건너뜀, M7a)."""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(MODEL_XML))
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.timestep = 0.002
    warnings = []
    if joint_limits:
        _widen_ranges(spec, joint_limits)
    else:
        warnings.append(("SIM-JOINT-RANGE-DEFAULT", {}))

    parallel_hand = parallel_hand or hand == "parallel"
    spec.delete(spec.body("camera_mount"))  # 원본 손목 카메라 마운트(질량·형상)는 지운다. 시점 카메라는 아래 _add_cameras가 `wrist`로 다시 더한다(결정 0066)
    gripper = spec.body("gripper")
    _add_cameras(spec, gripper, hand, base, table_z_mm, table_mm)
    if hand == "parallel":
        from . import mujoco_hand

        mujoco_hand.attach_parallel_hand(spec, gripper_width_mm or [[0, 0], [100, 84]], JAW_CONDIM, JAW_FRICTION)
        gripper.add_site(name="gripper_frame", pos=list(mujoco_hand.PARALLEL_FRAME_POS), quat=list(mujoco_hand.PARALLEL_FRAME_QUAT), group=3)
    else:
        gripper.add_site(name="gripper_frame", pos=list(GRIPPER_FRAME_POS), quat=list(GRIPPER_FRAME_QUAT), group=3)
    if parallel_hand:
        gripper.add_site(name="wrist_sonar", pos=[v / 1000.0 for v in SONAR_POS_MM], quat=[0, 1, 0, 0], group=3)  # 센서 막 중심. site z축이 광선 방향 = gripper_link -z(턱 끝 쪽)
    _replace_base_mount(spec, table_z_mm)
    spec.body("base").add_geom(name="base_box", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(BASE_BOX_POS), size=list(BASE_BOX_HALF), group=3, rgba=[0.5, 0.5, 0.5, 0.0])

    # base는 월드에 붙은 body라 MuJoCo가 base-shoulder(부모-자식) 접촉을 거르지 않는다: 받침 상자가 어깨 모터와 겹쳐 늘 닿으므로 쌍을 뺀다
    spec.add_exclude(name="base_shoulder", bodyname1="base", bodyname2="shoulder")
    for body_name in JAW_BODIES.values() if hand != "parallel" else ():  # 턱 충돌 geom만: 원본 collision_gripper(_mesh) 클래스(priority 1)로 거른다. 손목 서보 상자(priority 0)는 그대로
        for g in spec.body(body_name).geoms:
            if g.priority == 1 and g.contype != 0:
                g.condim = JAW_CONDIM
                g.friction = list(JAW_FRICTION)

    world = spec.worldbody
    table_z = table_z_mm / 1000.0
    if table_mm:
        _add_table(world, base, table_z_mm, float(table_mm["x"]), float(table_mm["y"]))
    else:  # 작업대 크기를 모르면 옛날처럼 끝없는 평면 하나
        world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, table_z], size=[2.0, 2.0, 0.01], friction=list(TABLE_FRICTION), rgba=[0.8, 0.8, 0.8, 1.0])

    if scene is not None:
        warnings += _add_scene(spec, scene, base, table_z_mm, parallel_hand)
    seen = set()
    for o in objects:
        if o.name in seen:
            raise ValueError(f"물체 이름이 겹친다: {o.name!r}")
        seen.add(o.name)
        if o.height_mm <= 0:
            warnings.append(("SIM-OBJECT-HEIGHT-DEFAULT", {"object": o.name, "height_mm": DEFAULT_OBJECT_HEIGHT_MM}))
        _add_object(spec, o, base, table_z_mm)
    return spec.compile(), warnings


def _replace_base_mount(spec, table_z_mm: float) -> None:
    """옛 받침 visual(base_so101_v2)을 지우고 새 J1 받침 메쉬를 visual로, 그 경계 상자를 충돌 geom(base_mount_box)으로 더한다(결정 0067·0077).
    메쉬 아래쪽 돌기(z −15.5mm까지, 판·프로파일 구멍에 꽂히는 핀으로 보임)는 충돌 상자에서 빼고 작업 면(table_z_mm) 위만 쓴다.
    결정 0077 메쉬는 판 위 고정판(base_link x −23~57, y ±52, 높이 약 22.6mm)을 포함해 상자가 고정판 전체를 덮는다(J1 모터 밑면 z 21.1까지, 고정판 위로 1.4mm 여유)."""
    import mujoco
    import trimesh

    base = spec.body("base")
    for g in list(base.geoms):
        if g.meshname == "base_so101_v2":
            spec.delete(g)
    m = trimesh.load(BASE_MOUNT_STL, force="mesh")
    spec.add_mesh(name="base_mount_h0", uservert=np.asarray(m.vertices, float).reshape(-1).tolist(), userface=np.asarray(m.faces, int).reshape(-1).tolist())
    base.add_geom(name="base_mount_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="base_mount_h0", contype=0, conaffinity=0, group=2, rgba=[0.2, 0.2, 0.22, 1.0], mass=0)
    lo, hi = m.bounds.copy()
    lo[2] = max(lo[2], table_z_mm / 1000.0)
    base.add_geom(name="base_mount_box", type=mujoco.mjtGeom.mjGEOM_BOX, pos=((lo + hi) / 2).tolist(), size=((hi - lo) / 2).tolist(), group=3, rgba=[0.5, 0.5, 0.5, 0.0])


def _add_table(world, base, table_z_mm: float, tx: float, ty: float) -> None:
    """결정 0067 작업대(H-3): 판 tx×ty(두께 PLATE_T_MM, 윗면 = 작업 면) + 40×80 프로파일 둘(판 아래) + 그 아래 책상 평면(바닥).
    판은 작업대 좌표 (0,0)~(tx,ty). 판 밖으로 떨어진 물체는 책상 평면에 놓인다."""
    import mujoco

    def box(name, x0, x1, y0, y1, z0, z1, rgba):
        c = np.array(table_to_model_mm((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, base, table_z_mm)) / 1000.0
        half = [abs(x1 - x0) / 2000.0, abs(y1 - y0) / 2000.0, abs(z1 - z0) / 2000.0]
        quat = list(_mat_quat(_rotz(-base.yaw_deg)))  # 작업대 축 → 모델(base_link) 축
        world.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=c.tolist(), quat=quat, size=half, friction=list(TABLE_FRICTION), rgba=rgba)

    box("table", 0, tx, 0, ty, -PLATE_T_MM, 0, [0.8, 0.8, 0.8, 1.0])
    for name, (y0, y1) in PROFILES_Y_MM.items():
        box(f"table_profile_{name}", 0, tx, y0, y1, PROFILE_Z_MM[0], PROFILE_Z_MM[1], [0.55, 0.57, 0.6, 1.0])
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, (table_z_mm + PROFILE_Z_MM[0]) / 1000.0], size=[2.0, 2.0, 0.01],
                   friction=list(TABLE_FRICTION), rgba=[0.45, 0.42, 0.4, 1.0])


def _widen_ranges(spec, limits: dict) -> None:
    """관절 range와 그 액추에이터 ctrlrange를 함께 넓힌다(range만 넓히면 목표가 옛 범위에서 잘린다). 그리퍼는 값(0~100)이 아니라 각도로: [v0 - 1°, v100 + 1°]."""
    for name, (mj_name, sign, offset) in JOINT_MAP.items():
        if name == "gripper":
            lo, hi = gripper_value_to_deg(0) - 1.0, gripper_value_to_deg(100) + 1.0
        elif name in limits:
            lo, hi = sorted(sign * v + offset for v in limits[name])
        else:
            continue
        rng = [math.radians(lo), math.radians(hi)]
        spec.joint(mj_name).range = rng
        spec.actuator(mj_name).ctrlrange = rng


def _add_object(spec, o: SimObject, base, table_z_mm: float) -> None:
    import mujoco

    height = o.height_mm if o.height_mm > 0 else DEFAULT_OBJECT_HEIGHT_MM
    x, y, z = table_to_model_mm(o.x_mm, o.y_mm, height / 2.0, base, table_z_mm)  # 상자 가운데 높이(바닥이 작업 면에 닿게)
    b = spec.worldbody.add_body(name=f"obj:{o.name}", pos=[x / 1000, y / 1000, z / 1000], quat=list(_quat_z(o.angle_deg - base.yaw_deg)))
    b.add_freejoint()
    b.add_geom(name=f"obj:{o.name}_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[o.length_mm / 2000, o.width_mm / 2000, height / 2000], mass=o.mass_g / 1000.0,
               friction=[1.0, 0.005, 0.0001], rgba=[0.9, 0.4, 0.1, 1.0])


def _add_scene(spec, scene, base, table_z_mm: float, parallel_hand: bool = False) -> list:
    """장면 부품: attach가 table이면 월드 고정 body, 링크면 그 링크 body의 자식. collide: false는 보이기만(contype=0 conaffinity=0). box 또는 메쉬(STL, mm)."""
    import mujoco

    warnings = []
    if parallel_hand:
        _wrist_mass(scene)
    for p in scene.parts:
        T = np.asarray(p.T, float)
        if p.name in WRIST_PARTS and not parallel_hand:
            warnings.append(("SIM-PART-SKIPPED", {"part": p.name, "reason": "병렬 그리퍼 전용(MuJoCo 손은 단동식)"}))
            continue
        if p.attach == "table":
            pos = np.array(table_to_model_mm(T[0, 3], T[1, 3], T[2, 3], base, table_z_mm)) / 1000.0
            quat = _mat_quat(_rotz(-base.yaw_deg) @ T[:3, :3])  # 작업대 축 -> 모델 축 회전(로봇 yaw만큼)
            parent = spec.worldbody
        else:
            body = LINK_BODY.get(p.attach)
            if body is None:
                raise ValueError(f"장면 부품 {p.name}: 알 수 없는 링크 {p.attach!r}")
            pos, quat, parent = T[:3, 3] / 1000.0, _mat_quat(T[:3, :3]), spec.body(body)
        b = parent.add_body(name=f"scene:{p.name}", pos=list(pos), quat=list(quat))
        if p.name == "wrist_bracket" and parallel_hand:  # 브래킷+센서 합계 질량·관성을 브래킷 body 하나에(센서 body는 질량 0). 동역학은 같다
            b.explicitinertial = 1
            b.mass, b.ipos, b.fullinertia = _wrist_mass(scene, T)
        lo, hi = p.mesh.bounds
        kw = {} if p.collide else {"contype": 0, "conaffinity": 0}
        if p.color:  # "#rrggbb": 3D(GUI)와 같은 색으로 뷰어에 보인다
            kw["rgba"] = [int(p.color[i:i + 2], 16) / 255.0 for i in (1, 3, 5)] + [1.0]
        if p.attach != "table":
            kw["density"] = 0  # 링크에 붙는 부품은 질량 0: 팔 동역학을 바꾸지 않는다
        if len(p.mesh.vertices) == 8 and len(p.mesh.faces) == 12:  # 꼭짓점 8개 상자 메쉬만 상자 geom으로(면 12개 이하라도 다른 모양이면 메쉬)
            half = (hi - lo) / 2000.0
            center = (hi + lo) / 2000.0
            b.add_geom(name=f"scene:{p.name}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, pos=list(center), size=list(half), **kw)
        else:
            mesh_name = f"scene_mesh:{p.name}"
            spec.add_mesh(name=mesh_name, uservert=(p.mesh.vertices / 1000.0).astype(float).reshape(-1).tolist(), userface=p.mesh.faces.astype(int).reshape(-1).tolist())
            b.add_geom(name=f"scene:{p.name}_geom", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh_name, **kw)  # shortcut: 메시 충돌은 볼록 껍질, 오목한 브래킷은 CoACD 분해로 바꿀 때 정밀해진다
    return warnings


def _wrist_mass(scene, T=None):
    """(질량 kg, 무게중심 m, fullinertia kg·m²)를 부품 body 프레임으로. 값은 arm/parts_eval.mass_properties(PLA 벽+채움 추정, 슬라이서 무게가 오면 거기서 바뀐다). T=None이면 두 부품이 있는지만 확인."""
    by = {p.name: p for p in scene.parts}
    if not WRIST_PARTS & by.keys():
        return None  # 손목 부품이 없는 장면(병렬 손만): 질량 지정 없음
    if not WRIST_PARTS <= by.keys():
        raise ValueError(f"손목 초음파 부품은 {sorted(WRIST_PARTS)} 둘 다 있어야 한다")
    if T is None:
        return None
    from . import parts_eval

    mp = parts_eval.mass_properties({"bracket": by["wrist_bracket"].mesh, "sensor": by["wrist_hcsr04"].mesh})
    R, t = T[:3, :3], T[:3, 3]
    com = R.T @ (np.array(mp["com_mm"]) - t)  # gripper_link 좌표 -> body 프레임
    I = R.T @ np.array(mp["inertia_g_mm2"]) @ R * 1e-9  # g·mm² -> kg·m²
    return mp["mass_g"] / 1000.0, (com / 1000.0).tolist(), [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]


WRIST_PARTS = {"wrist_bracket", "wrist_hcsr04"}
SONAR_POS_MM = (0.0, -66.5, -32.3)  # 센서 막 중심(gripper_link). URDF 손 메쉬와 센서 면 간격을 CAD로 확인 중이라 바뀔 수 있다


def _rotz(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def geom_roles(model) -> list[str]:
    """geom id별 접촉 보고용 역할 이름(13.4): table / jaw_fixed / jaw_moving(병렬 손은 clamp_right / clamp_left) / obj:<이름> / scene:<이름> / arm."""
    import mujoco

    parallel = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "clamp_right") >= 0
    jaws = {model.body(n).id: n for n in ("clamp_right", "clamp_left")} if parallel else {model.body("gripper").id: "jaw_fixed", model.body("moving_jaw_so101_v1").id: "jaw_moving"}
    roles = []
    for g in range(model.ngeom):
        body = int(model.geom_bodyid[g])
        bname = model.body(body).name
        if model.geom(g).name == "table":
            roles.append("table")
        elif body in jaws and (model.geom_priority[g] == 1 or jaws[body] == "jaw_moving"):  # 손목 서보 상자·손 본체(priority 0)는 arm
            roles.append(jaws[body])
        elif bname.startswith(("obj:", "scene:")):
            roles.append(bname)
        else:
            roles.append("arm")
    return roles
