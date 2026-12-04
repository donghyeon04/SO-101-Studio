"""3D 장면 (gui-spec G3). 브라우저 없이 서버 쪽 장면 값을 본다."""

import asyncio
import math
import time
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("viser")

from nicegui.testing import user_simulation

from so101_studio.arm.kinematics import ARM_JOINTS
from so101_studio.core.frames import robot_to_table
from so101_studio.core.types import DetectedObject, JointState
from so101_studio.gui import app as gui_app
from so101_studio.gui.backend import Backend
from so101_studio.gui.scene3d import urdf_cfg


@pytest.fixture(scope="module")
def backend3d():
    backend = Backend(log_root=None, viser_port=0)
    yield backend
    backend.close()


def _wait_for(check, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return True
        time.sleep(0.02)
    return False




def test_urdf_cfg_follows_urdf_joint_order_and_gripper_mapping():
    q = JointState(10, 20, 30, 40, 50, 0)
    got = urdf_cfg(q, ("gripper", "wrist_roll", "shoulder_pan"))
    assert got == pytest.approx([math.radians(-10), math.radians(50), math.radians(10)])


def test_urdf_cfg_display_offset_only_shifts_the_shown_joint():
    q = JointState(10, 20, 30, 40, 50, 0)
    got = urdf_cfg(q, ("wrist_roll", "wrist_flex"), offsets_deg={"wrist_roll": 90})  # 3D 표시만 90° 보정, 다른 관절·IK는 그대로
    assert got == pytest.approx([math.radians(140), math.radians(40)])


def test_urdf_cfg_parallel_gripper_is_half_gap_in_meters():
    """REQ-041: 병렬 URDF의 gripper는 직선 관절(m). 값 50이면 폭 42mm -> 오른쪽 +0.021, 왼쪽 -0.021."""
    q = JointState(0, 0, 0, 0, 0, 50)
    got = urdf_cfg(q, ("gripper", "gripper_left", "shoulder_pan"), [[0, 0], [100, 84]])
    assert got == pytest.approx([0.021, -0.021, 0.0])


def test_urdf_cfg_covers_every_actuated_joint(backend3d):
    names = backend3d.scene._names
    assert set(names) == set(ARM_JOINTS) | {"gripper"}


def test_tool_frame_follows_status_on_the_same_table_coordinates(backend3d):
    assert _wait_for(lambda: backend3d.state.status is not None)
    st = backend3d.arm.status()
    backend3d.scene.update_status(st)
    t = st.tool
    x, y, z = t.x_mm, t.y_mm, t.z_mm - backend3d.arm.cfg.table_z_mm
    assert np.asarray(backend3d.scene._tool.position) * 1000 == pytest.approx([x, y, z], abs=1e-3)


def test_real_arm_moves_within_a_status_period(backend3d):
    assert _wait_for(lambda: backend3d.state.status is not None)
    q = backend3d.arm.status().joints
    before = np.array(backend3d.scene._tool.position)
    goal = replace(q, shoulder_pan=q.shoulder_pan + (10 if q.shoulder_pan < 0 else -10))
    assert backend3d.arm.move_joints(goal, 100).status == "ok"
    assert _wait_for(lambda: np.linalg.norm(np.array(backend3d.scene._tool.position) - before) > 0.01, 0.2)


def test_urdf_root_sits_where_kinematics_says_the_shoulder_is(backend3d):
    from so101_studio.arm.kinematics import PAN_AXIS_X_MM

    base = backend3d.arm.ws.base
    root = backend3d.scene.server.scene._handle_from_node_name["/real"]
    ox, oy = robot_to_table(-PAN_AXIS_X_MM, 0.0, base)
    assert np.asarray(root.position) * 1000 == pytest.approx([ox, oy, -backend3d.arm.cfg.table_z_mm])


def test_preview_arm_hidden_until_asked(backend3d):
    scene = backend3d.scene
    assert scene._preview_root.visible is False
    scene.set_preview(backend3d.arm.status().joints)
    assert scene._preview_root.visible is True
    scene.set_preview(None)
    assert scene._preview_root.visible is False


def test_objects_are_drawn_and_replaced(backend3d):
    scene = backend3d.scene
    handles = scene.server.scene._handle_from_node_name
    assert [n for n in handles if n.startswith("/objects/")]  # 시작할 때 수동 입력 물체를 그린다
    scene.set_objects([DetectedObject("only", 300, 200, 45, 30, 100, 1.0, "manual")])
    assert [n for n in handles if n.startswith("/objects/")] == ["/objects/only"]
    box = handles["/objects/only"]
    assert np.asarray(box.position) == pytest.approx([0.3, 0.2, 0.015])


def test_viser_binds_to_localhost_only(backend3d):
    assert backend3d.scene.url.startswith("http://127.0.0.1:")
    port = backend3d.scene.server.get_port()
    assert backend3d.scene.url_for("192.168.0.12") == f"http://192.168.0.12:{port}"  # 다른 기기는 연 호스트로 3D를 연다(gui-spec 12.6)
    assert backend3d.scene.url_for("::1") == f"http://[::1]:{port}" and backend3d.scene.url_for(None) == backend3d.scene.url
    assert backend3d.scene.server._websock_server._host == "127.0.0.1"


@pytest.mark.parametrize("path,shown", [("/", True), ("/manual", True), ("/safety", True), ("/logs", False)])
def test_scene_iframe_only_on_3d_pages(backend3d, path, shown):
    backend3d.owner = None

    async def go():
        async with user_simulation(gui_app.make_root(backend3d)) as user:
            await user.open(path)
            await user.should_see(marker="page-title")
            if shown:
                await user.should_see(marker="scene3d")
            else:
                await user.should_not_see(marker="scene3d")

    asyncio.run(go())


def test_simplify_keeps_shape_with_far_fewer_faces():
    import trimesh

    from so101_studio.gui.scene3d import simplify

    mesh = trimesh.creation.icosphere(subdivisions=5, radius=0.05, face_colors=(255, 210, 0, 255))
    small = simplify(mesh, 0.005)
    assert len(small.faces) < len(mesh.faces) / 4
    assert small.extents == pytest.approx(mesh.extents, abs=0.005)
    assert tuple(small.visual.main_color) == (255, 210, 0, 255)  # URDF 재질 색을 잃지 않는다
    assert len(simplify(mesh, 1e-6).faces) == len(mesh.faces)  # 격자가 아주 작으면 그대로다


def test_layers_hide_and_show_their_nodes(backend3d):
    scene = backend3d.scene
    try:
        for name, nodes in scene._layer_nodes.items():
            scene.set_layer(name, False)
            assert all(node.visible is False for node in nodes), name
            scene.set_layer(name, True)
            assert all(node.visible is True for node in nodes), name
    finally:
        for name in scene.layers:
            scene.set_layer(name, True)


def test_preview_layer_stays_off_when_a_plan_arrives_and_returns_when_turned_on(backend3d):
    scene = backend3d.scene
    joints = backend3d.arm.status().joints
    try:
        scene.set_layer("preview", False)
        scene.set_preview(joints)
        assert scene._preview_root.visible is False
        scene.set_layer("preview", True)
        assert scene._preview_root.visible is True
        scene.set_preview(None)
        scene.set_layer("preview", True)
        assert scene._preview_root.visible is False  # 계산 자세가 없으면 켜도 보이지 않는다
    finally:
        scene.set_layer("preview", True)
        scene.set_preview(None)


def test_objects_layer_survives_redrawing_the_objects(backend3d):
    scene = backend3d.scene
    try:
        scene.set_layer("objects", False)
        scene.set_objects([])
        assert scene._objects_root.visible is False
        scene.set_layer("objects", True)
        assert scene._objects_root.visible is True
    finally:
        scene.set_layer("objects", True)


def test_scene_parts_on_table_and_on_link(backend3d):
    """결정 0043-4·REQ-040: 작업대 부품은 /parts 아래, 링크 부품은 그 링크 노드 아래(팔을 따라 움직임). 모르는 링크는 건너뛴다."""
    from types import SimpleNamespace

    import trimesh

    box = trimesh.creation.box((80.0, 60.0, 40.0))
    T = np.eye(4)
    T[:3, 3] = (100.0, 200.0, 20.0)
    parts = [SimpleNamespace(name="station", attach="table", T=T, mesh=box, color="#8a8f98"),
             SimpleNamespace(name="bracket", attach="wrist_link", T=np.eye(4), mesh=box, color=None),
             SimpleNamespace(name="ghost", attach="no_such_link", T=np.eye(4), mesh=box, color=None)]
    scene = backend3d.scene
    scene.set_parts(SimpleNamespace(parts=parts))
    nodes = scene.server.scene._handle_from_node_name
    assert "/parts/part_station" in nodes
    assert np.allclose(nodes["/parts/part_station"].position, (0.1, 0.2, 0.02))
    bracket = [n for n in nodes if n.endswith("/wrist_link/part_bracket")]
    assert len(bracket) == 1 and bracket[0].startswith("/real/")
    driven = {h.name for h in scene._real._joint_frames}  # ViserUrdf가 관절 각도로 움직이는 링크 노드
    assert bracket[0].removesuffix("/part_bracket") in driven  # 아니면 viser가 빈 노드를 새로 만들어 부품이 팔 받침 자리에 멈춘다
    assert not any("ghost" in n for n in nodes)
    scene.set_parts(None)
    assert not any("part_" in n for n in scene.server.scene._handle_from_node_name)


def test_saved_workspace_is_redrawn_without_restart(backend3d):
    """작업대·좌표를 저장하면 3D의 작업대 크기, 배출 구역, 팔 자리가 바로 바뀐다(다시 시작하지 않아도)."""
    scene, ws = backend3d.scene, backend3d.arm.ws
    before = tuple(scene._real_root.position)
    moved = replace(ws, table_mm={"x": 700.0, "y": 450.0}, robot_base_in_table={**ws.robot_base_in_table, "y_mm": ws.base.y_mm + 11},
                    drop_zones={"left": {"x_mm": 100, "y_mm": 150}})
    try:
        scene.set_workspace(moved)
        table = scene._layer_nodes["table"][0]
        assert tuple(table.dimensions[:2]) == pytest.approx((0.7, 0.45))
        assert scene._real_root.position[1] == pytest.approx(before[1] + 0.011) and scene._preview_root.position[1] == pytest.approx(before[1] + 0.011)
        assert [z.name for z in scene._layer_nodes["zones"] if "/demo-" not in z.name] == ["/zones/left"]  # 시연 놓는 자리(결정 0090)는 따로 남는다
        assert {"/zones/demo-A", "/zones/demo-B", "/zones/demo-C"} <= {z.name for z in scene._layer_nodes["zones"]}
    finally:
        scene.set_workspace(ws)
    assert tuple(scene._real_root.position) == pytest.approx(before)


def test_held_box_follows_the_tool_and_is_left_where_dropped(backend, monkeypatch):
    """피드백 F3: 기구학 엔진에서 쥔 물체(ArmService.held)는 원래 자리 상자를 숨기고 손끝을 따라 그린다. 비면 그 자리 면 위에 내려 둔다."""
    from types import SimpleNamespace

    obj = backend.objects()[0]
    handles = backend.scene.server.scene._handle_from_node_name
    held = {"object": obj, "obj_in_tool_mm": [0.0, 0.0, -20.0], "obj_yaw_in_tool_deg": 0.0}
    monkeypatch.setattr(type(backend.sim), "held", property(lambda self: held_box[0]))
    held_box = [held]
    status = SimpleNamespace(joints=backend.sim.status().joints)
    try:
        backend._on_held(status)
        assert "/held" in handles and f"/objects/{obj.id}" not in handles
        backend._changed_objects()  # 목록을 다시 그려도 쥔 물체는 원래 자리에 다시 나타나지 않는다
        assert f"/objects/{obj.id}" not in handles
        tool = backend.sim.kin.fk(status.joints)
        want = np.array([tool.x_mm, tool.y_mm, tool.z_mm]) + backend.sim.kin.tool_axes(status.joints) @ np.array([0.0, 0.0, -20.0])  # 손끝 축 기준
        assert np.asarray(handles["/held"].position) * 1000 == pytest.approx(want, abs=1.0)
        held_box[0] = None
        backend._on_held(status)
        assert "/held" not in handles and f"/placed/{obj.id}" in handles
        backend.reset_objects()
        assert f"/placed/{obj.id}" not in handles
    finally:
        held_box[0] = None
        backend.scene._held_id = None
        backend.reset_objects()
