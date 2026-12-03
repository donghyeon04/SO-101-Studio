"""M7a 부품 사전 평가(arm/parts_eval.py): 센서 오프셋이 H4 평가값과 같고, 질량·간섭이 말이 되는 범위인지."""
import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import trimesh

from so101_studio.arm import parts_eval as pe


@pytest.fixture(scope="module")
def kin():
    return pe._kin()  # torch를 메쉬보다 먼저 읽는다(Windows DLL)


@pytest.fixture(scope="module")
def parts(kin):
    return pe.load_parts()


def test_sensor_offset_matches_the_h4_evaluation(parts):
    o = pe.sensor_offset(parts)["diff_mm"]
    assert abs(o["x"]) < 0.5 and abs(o["y"]) < 0.5 and -3.0 < o["z"] < 0.0  # {0.0, 66.5, 92.0}. z 92는 HC-SR04 모델 없이 낸 추정(결정 0077): 이 모델의 뒷면을 센서판에 붙이면 89.5


def test_mass_is_estimated_and_static_torque_grows_a_little(parts, kin):
    mp = pe.mass_properties(parts)
    assert 10 < mp["mass_g"] < 60 and mp["parts"]["sensor"]["mass_g"] == pe.SENSOR_G
    t = pe.static_torque(mp, kin)
    for row in t.values():
        for j in row.values():
            assert 0 <= j["added_nm"] < 0.1 and j["with_nm"] < pe.STALL_NM


def test_bracket_keeps_clear_of_the_arm_links_at_the_wrist_limits(parts, kin):
    """결정 0077 새 브래킷은 손목을 감싸 볼록 껍질끼리는 겹친다(joint_end_interference -2.7). 실제 메쉬끼리(coal BVH)로 손목 한계에서 떨어져 있는지 본다(최소 약 0.45mm)."""
    import coal

    from so101_studio.arm.collision import _T

    def bvh(v, f):
        b = coal.BVHModelOBBRSS()
        b.beginModel(len(f), len(v))
        b.addVertices(np.asarray(v, float))
        b.addTriangles(np.asarray(f, np.int64))
        b.endModel()
        return b

    root = ET.parse(pe.URDF).getroot()
    links = {}
    for name in ("wrist_link", "lower_arm_link"):
        ms = []
        for vis in root.find(f"link[@name='{name}']").findall("visual"):
            o, g = vis.find("origin"), vis.find("geometry/mesh")
            m = trimesh.load(pe.URDF.parent / g.get("filename"), force="mesh")
            T = trimesh.transformations.euler_matrix(*[float(x) for x in o.get("rpy").split()], axes="sxyz")
            T[:3, 3] = [float(x) for x in o.get("xyz").split()]
            ms.append(m.apply_transform(T))
        m = trimesh.util.concatenate(ms)
        links[name] = bvh(m.vertices, m.faces)
    ours = [bvh(p.vertices / 1000.0, p.faces) for p in parts.values()]
    best = math.inf
    for wf in (-103.6, 0, 103.6):
        for wr in (-168.8, 0, 168.8):
            for ls, ef in ((0, 0), (-100, 100)):
                pe._pose(kin, [0, ls, ef, wf, wr])
                Tg = kin.robot.get_T_world_frame("gripper_link")
                for b in ours:
                    for ln, lb in links.items():
                        r = coal.DistanceResult()
                        coal.distance(b, _T(Tg), lb, _T(kin.robot.get_T_world_frame(ln)), coal.DistanceRequest(), r)
                        best = min(best, r.min_distance * 1000)
    assert best > 0.2


def test_wrist_camera_arm_no_longer_blocks_the_beam(parts):
    b = pe.beam_clearance(parts)
    assert all(v is None for k in ("닫힘", "최대 열림") for v in b[k].values())  # 손 메쉬(카메라 뺀 것)도 턱도 원뿔 안에 없다
    assert pe.hand_overlap(parts)["sensor"] == 0  # 새 브래킷(결정 0077)은 손을 감싸 경계 상자에 손 점이 들어온다


def test_overhang_stays_small(parts):
    o = pe.overhang(parts)
    assert o["best_pct"] < 10  # 결정 0077 브래킷은 세 조각 합본이라 조각마다 출력 방향이 다르다. 합본 한 방향 기준(7.7%)


def test_scene_yaml_can_attach_the_parts_to_gripper_link(tmp_path):
    from so101_studio.core.scene import load_scene
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "scene.yaml").write_text("parts:\n" + "".join(f"  - {{name: {n}, file: {pe.SCENE_DIR / (n + '.stl')}, attach: gripper_link}}\n".replace("\\", "/") for n in pe.NAMES.values()), encoding="utf-8")
    sc = load_scene(cfg / "scene.yaml")
    assert [p.attach for p in sc.parts] == ["gripper_link"] * 2 and all(len(p.mesh.faces) > 10 for p in sc.parts)
