"""물체 선택 정책 (system-architecture.md 5절 DECIDE): 도달 범위 밖 제외 -> 팔에서 가까운 순."""
import math

from ..core import frames
from ..core.config import WorkspaceConfig
from ..core.types import DetectedObject


def radial_mm(obj: DetectedObject, ws: WorkspaceConfig) -> float:
    x, y = frames.table_to_robot(obj.x_mm, obj.y_mm, ws.base)
    return math.hypot(x, y)


def reachable(obj: DetectedObject, ws: WorkspaceConfig, unconfirmed: bool = False) -> bool:
    """수직 하강으로 닿는 반경(measurements.md T6 사전 조사: 약 80~260mm)을 여유를 두고 쓴다.
    unconfirmed: 확인(CHECK) 전 레이더 후보면 True. 최대 반경에 workspace.yaml candidate_reach_margin_mm를 더해 거른다(REQ-065, ultrasonic-spec 5절 5).
    확정한 물체·수동 입력(False)은 집기 범위 그대로다."""
    margin = ws.candidate_reach_margin_mm if unconfirmed else 0.0
    return ws.pick_reach_mm["min"] <= radial_mm(obj, ws) <= ws.pick_reach_mm["max"] + margin


def _pickable(obj: DetectedObject, ws: WorkspaceConfig, unconfirmed: bool, x_max_mm: float | None) -> bool:
    return reachable(obj, ws, unconfirmed) and (x_max_mm is None or obj.x_mm <= x_max_mm)


def choose(objects: list[DetectedObject], ws: WorkspaceConfig, unconfirmed: bool = False, x_max_mm: float | None = None) -> DetectedObject | None:
    """x_max_mm: 작업대 x가 이보다 큰 후보는 고르지 않는다(시연 목록의 집을 물체 자리, 11.3.6)."""
    cands = [o for o in objects if _pickable(o, ws, unconfirmed, x_max_mm)]
    return min(cands, key=lambda o: radial_mm(o, ws)) if cands else None


def explain(objects: list[DetectedObject], ws: WorkspaceConfig, chosen: DetectedObject | None, unconfirmed: bool = False, x_max_mm: float | None = None) -> dict:
    """왜 이 물체를 골랐는지(또는 못 골랐는지)를 GUI 표·이벤트 기록용 dict로 (REQ-007)."""
    rows = [{"id": o.id, "x_mm": o.x_mm, "y_mm": o.y_mm, "angle_deg": o.angle_deg, "width_mm": o.width_mm,
             "radial_mm": round(radial_mm(o, ws), 1), "reachable": _pickable(o, ws, unconfirmed, x_max_mm)} for o in objects]
    if chosen is None:
        reason = "도달 가능한 물체가 없음" if objects else "스캔된 물체가 없음"
    else:
        reason = f"도달 가능한 {sum(r['reachable'] for r in rows)}개 중 팔에서 가장 가까움 ({radial_mm(chosen, ws):.0f}mm)"
    if x_max_mm is not None and (n := sum(o.x_mm > x_max_mm and reachable(o, ws, unconfirmed) for o in objects)):
        reason += f", 작업대 x {x_max_mm:.0f}mm 초과 {n}개는 시연 집기 자리 밖이라 제외"
    return {"objects": rows, "chosen": chosen.id if chosen else None, "reason": reason}
