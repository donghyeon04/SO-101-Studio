"""REQ-123(H-2, 결정 0077): URDF base_link의 J1 받침 메쉬가 최종 STEP "로봇팔 몸통"의 작업대 z 24 아래 자리에 있다."""
import numpy as np
import pytest
import trimesh

from so101_studio.arm.kinematics import PAN_AXIS_X_MM
from so101_studio.core.config import load_workspace

CAD_TABLE_Z_MM = -2.9  # 받침 CAD가 가정한 작업대 면 높이. 설정 table_z_mm는 12-03부터 -32.9(팔이 판보다 높음)라 메쉬와 같이 못 쓴다


def test_base_mount_mesh_sits_on_the_profile_and_the_board_plate():
    """base_mount_h0.stl = 최종 STEP 받침을 작업대 z 24(J1 모터 밑면)에서 자른 아래. 프로파일 위 몸통(y -40~2)과 판 위 고정판(x 160~265, y 0~40, 높이 17.4)."""
    v = trimesh.load("assets/assets/base_mount_h0.stl", force="mesh").vertices * 1000.0  # base_link mm
    ws = load_workspace("config/workspace.yaml")
    b = ws.base
    t = np.column_stack([b.x_mm - v[:, 1], b.y_mm + v[:, 0] - PAN_AXIS_X_MM, v[:, 2] - CAD_TABLE_Z_MM])  # yaw 90: 로봇 x -> 작업대 +y
    assert t.min(0).tolist() == pytest.approx([160.2, -40.1, -12.6], abs=0.6) and t.max(0).tolist() == pytest.approx([264.8, 40.0, 24.0], abs=0.6)
