"""수동 입력 화면: 작업대 평면에서 클릭으로 물체를 추가·이동하고, 표로 본다 (gui-spec 3절). 작업 공간용 작은 평면도 여기 있다."""

import html

from nicegui import run, ui

from ...core.config import WorkspaceConfig
from .. import theme
from ..backend import MOTION_TEXT, OBJECTS_LOCKED_TEXT
from ..pages.common import HEIGHT_HINT, Controls, meta_number, nudge_pad


def demo_slots(backend) -> list[dict]:
    """시연 목록의 놓는 자리(결정 0090, 11.3.6). 목록을 안 쓰면 빈 목록."""
    demo = backend.studio.task.demo
    return demo.objects if demo else []


def plane_svg(table_mm: dict, objects, zones: dict, base, reach_mm: dict, selected: str | None = None, slots=()) -> str:
    """위에서 본 작업대. SVG 좌표는 mm이고 y만 뒤집는다(작업대는 y가 위로 간다). slots: 시연 목록 항목(놓는 자리와 이름)."""
    w, h = table_mm["x"], table_mm["y"]
    parts = [f'<rect x="0" y="0" width="{w}" height="{h}" fill="{theme.CARD}" stroke="{theme.CONTROL_BORDER}" stroke-width="2"/>']
    for x in range(10, int(w), 10):  # 판 시트(결정 0076)와 같은 10mm 가는 선, 50mm 굵은 선, 50mm마다 좌표 숫자
        major = x % 50 == 0
        parts.append(f'<line x1="{x}" y1="0" x2="{x}" y2="{h}" stroke="{theme.CONTROL_BORDER if major else theme.LINE}" stroke-width="{1.4 if major else 0.6}"/>')
        if major:
            parts.append(f'<text x="{x}" y="{h - 8}" text-anchor="middle" font-size="12" fill="{theme.MUTED}">{x}</text>')
    for y in range(10, int(h), 10):
        major = y % 50 == 0
        parts.append(f'<line x1="0" y1="{h - y}" x2="{w}" y2="{h - y}" stroke="{theme.CONTROL_BORDER if major else theme.LINE}" stroke-width="{1.4 if major else 0.6}"/>')
        if major:
            parts.append(f'<text x="6" y="{h - y + 4}" font-size="12" fill="{theme.MUTED}">{y}</text>')
    bx, by = base.x_mm, h - base.y_mm
    for r in (reach_mm["min"], reach_mm["max"]):
        parts.append(f'<circle cx="{bx}" cy="{by}" r="{r}" fill="none" stroke="{theme.MUTED}" stroke-dasharray="8 6"/>')
    parts.append(f'<circle cx="{bx}" cy="{by}" r="10" fill="{theme.MUTED}"/>')
    parts.append(f'<text x="{bx + 16}" y="{by + 6}" font-size="18" fill="{theme.MUTED}">팔</text>')
    ws = WorkspaceConfig(table_mm, {"x_mm": base.x_mm, "y_mm": base.y_mm, "yaw_deg": base.yaw_deg}, zones, reach_mm=reach_mm)
    for name, zone in zones.items():
        x, y = zone["x_mm"], h - zone["y_mm"]
        zw, zh = zone.get("w_mm", 80), zone.get("h_mm", 80)  # 옛 점 형식은 80x80 표시(11.3.5)
        parts.append(f'<rect x="{x - zw / 2}" y="{y - zh / 2}" width="{zw}" height="{zh}" fill="{theme.OK}" fill-opacity="0.2" stroke="{theme.OK}"/>')
        parts.append(f'<text x="{x - zw / 2}" y="{y - zh / 2 - 6}" font-size="16" fill="{theme.OK}">배출</text>')
        for i, (sx, sy) in enumerate(ws.zone_slots(name) or []):  # 팔이 놓는 칸(가까운 순 번호)
            parts.append(f'<circle cx="{sx}" cy="{h - sy}" r="6" fill="{theme.OK}"/><text x="{sx + 8}" y="{h - sy + 5}" font-size="13" fill="{theme.OK}">{i + 1}</text>')
    for d in slots:  # 놓는 자리: 쥔 물체의 긴 축은 턱 축(yaw_deg)과 수직이다
        sl = d["slot"]
        x, y = sl["x_mm"], h - sl["y_mm"]
        parts.append(
            f'<g transform="translate({x:.1f} {y:.1f}) rotate({-(sl["yaw_deg"] + 90):.1f})">'
            f'<rect x="{-d["length_mm"] / 2:.1f}" y="{-d["width_mm"] / 2:.1f}" width="{d["length_mm"]}" height="{d["width_mm"]}" fill="{theme.OK}" fill-opacity="0.12" stroke="{theme.OK}" stroke-dasharray="6 4"/></g>'
            f'<text x="{x:.1f}" y="{y + 6:.1f}" text-anchor="middle" font-size="18" fill="{theme.OK}">{html.escape(str(d["id"]))}</text>'
        )
    for o in objects:
        x, y = o.x_mm, h - o.y_mm
        color = theme.ACCENT if o.id == selected else theme.MUTED
        angle = -(o.angle_deg or 0.0)  # SVG 회전은 시계 방향이다
        parts.append(
            f'<g transform="translate({x:.1f} {y:.1f}) rotate({angle:.1f})">'
            f'<rect x="{-o.length_mm / 2:.1f}" y="{-o.width_mm / 2:.1f}" width="{o.length_mm}" height="{o.width_mm}" fill="{color}" fill-opacity="0.75" stroke="{color}"/></g>'
        )
        parts.append(f'<text x="{x:.1f}" y="{y - o.width_mm / 2 - 8:.1f}" text-anchor="middle" font-size="18" fill="{theme.TEXT}">{html.escape(o.id)}</text>')
    return "".join(parts)


def reachable_text(backend, o) -> str:
    return "닿음" if backend.object_reachable(o) else "안 닿음"


def _plane(backend, on_mouse=None, selected=lambda: None, classes: str = "w-full plane") -> ui.interactive_image:
    table = backend.arm.ws.table_mm
    image = ui.interactive_image(
        size=(table["x"], table["y"]), on_mouse=on_mouse, events=["click"] if on_mouse else [], cross=bool(on_mouse), sanitize=False
    ).classes(classes).mark("plane")

    def redraw() -> None:
        image.content = plane_svg(table, backend.objects(), backend.arm.ws.drop_zones, backend.arm.ws.base, backend.arm.ws.reach_mm, selected(), demo_slots(backend))

    redraw()
    ui.timer(0.5, redraw)
    return image


def mini_view(backend) -> None:
    _plane(backend, selected=lambda: backend.state.chosen)


def page(backend, client_id: str, actions) -> None:
    controls = Controls(backend, client_id, block_during_task=False)  # 실행 중에도 물체를 더할 수 있다
    table_h = backend.arm.ws.table_mm["y"]
    state: dict = {"selected": None}
    locked = backend._physical()  # MuJoCo는 물체를 시작할 때 놓는다(gui-spec 12.8): 편집 버튼을 끈다

    def lock(element, needs=()):
        return element.disable() or element if locked else controls.add(element, needs=needs)

    columns = [
        {"name": "id", "label": "물체", "field": "id", "align": "left"},
        {"name": "x", "label": "x (mm)", "field": "x"},
        {"name": "y", "label": "y (mm)", "field": "y"},
        {"name": "angle", "label": "각도 (°)", "field": "angle"},
        {"name": "width", "label": "폭 (mm)", "field": "width"},
        {"name": "length", "label": "길이 (mm)", "field": "length"},
        {"name": "height", "label": "높이 (mm)", "field": "height"},
        {"name": "reach", "label": "닿는지", "field": "reach", "align": "left"},
    ]

    def rows() -> list[dict]:
        return [
            {"id": o.id, "x": round(o.x_mm), "y": round(o.y_mm), "angle": round(o.angle_deg or 0), "width": round(o.width_mm),
             "length": round(o.length_mm), "height": "높이 필요" if o.id in needed else (round(o.height_mm) or "-"), "reach": reachable_text(backend, o)}
            for needed in [backend.height_needed()] for o in backend.objects()
        ]

    def refresh_table() -> None:
        table.rows = rows()
        kept = [r for r in table.rows if r["id"] == state["selected"]]
        table.selected = kept
        remove_button.enabled = bool(controls.allowed and kept and not locked)

    def selected_changed(e) -> None:
        state["selected"] = e.selection[0]["id"] if e.selection else None
        refresh_table()

    async def clicked(e) -> None:
        if locked:
            ui.notify(OBJECTS_LOCKED_TEXT, type="warning")
            return
        x, y = round(e.image_x, 1), round(table_h - e.image_y, 1)
        if mode.value == "move" and state["selected"]:
            backend.move_object(state["selected"], x, y)
        else:
            if not all(m.valid for m in (angle, width, length, height)):  # 더하기만 칸을 읽는다: 옮기기는 막지 않는다 (12.7.4)
                ui.notify("각도·폭·길이·높이를 먼저 고치세요", type="warning")
                return
            state["selected"] = backend.add_object(x, y, float(angle.value), float(width.value), float(length.value), float(height.value))
        refresh_table()

    async def plane_clicked(e) -> None:  # guard는 이벤트 인자를 넘기지 않는다
        await controls.guard(lambda: clicked(e))()

    async def apply_height() -> None:
        if state["selected"] and (height.value or 0) > 0:
            backend.set_object_height(state["selected"], float(height.value))
            refresh_table()

    async def remove() -> None:
        if state["selected"]:
            backend.remove_object(state["selected"])
            state["selected"] = None
            refresh_table()

    async def reset() -> None:
        await run.io_bound(backend.reset_objects)
        state["selected"] = None
        refresh_table()

    async def undo() -> None:  # gui-spec 12.9 (나): 화면에서만 바꾼 물체를 바로 전으로. 중간 값 알림은 띄우지 않는다
        if not backend.undo_objects():
            ui.notify("되돌릴 물체 변경이 없습니다", type="info")
            return
        if state["selected"] not in {o.id for o in backend.objects()}:
            state["selected"] = None
        refresh_table()

    if not locked:
        ui.keyboard(on_key=lambda e: controls.guard(undo)() if e.action.keydown and not e.action.repeat and e.modifiers.ctrl
                    and str(e.key).lower() == "z" else None)  # 입력칸 안의 Ctrl+Z는 브라우저가 그 칸을 되돌린다

    with actions:
        lock(ui.button("되돌리기", icon="undo", on_click=controls.guard(undo)).props("outline no-caps").tooltip(
            "물체를 바로 전으로 되돌린다(Ctrl+Z). 팔은 움직이지 않는다").mark("objects-undo"))
        lock(ui.button("처음 물체로", on_click=controls.guard(reset)).props("outline no-caps").mark("reset-objects"))
        remove_button = ui.button("지우기", on_click=controls.guard(remove)).props("outline no-caps").mark("remove-object")

    with ui.row().classes("w-full no-wrap items-start gap-4"):
        with ui.column().classes("flex-1 min-w-0 gap-2"):
            _plane(backend, on_mouse=plane_clicked, selected=lambda: state["selected"], classes="w-full plane plane-large")
            ui.label("작업대를 클릭해 물체를 놓습니다. 점선은 팔이 닿는 범위입니다").classes("page-body")
        with ui.column().classes("control-column gap-3"):
            if locked:
                ui.label(OBJECTS_LOCKED_TEXT).classes("page-body text-warning").mark("objects-locked")
            with ui.card().classes("w-full gap-2"):
                ui.label("클릭하면").classes("card-title")
                mode = lock(
                    ui.toggle({"add": "새 물체", "move": "고른 물체 옮기기"}, value="add").props("no-caps spread").classes("w-full").mark("plane-mode")
                )
                fields = {}
                for key, text, value, hard in (("angle", "각도 (°)", 0.0, (0, 180)), ("width", "폭 (mm)", 30.0, (5, 110)),
                                               ("length", "길이 (mm)", 100.0, (5, 300)), ("height", "높이 (mm, 0 = 모름)", 0.0, None)):
                    ui.label(text).classes("stat-label")  # 수동 입력은 지금 범위 그대로(hard 덮어쓰기, 12.7.1 obj.*)
                    fields[key] = meta_number(f"obj.{key}", value, label=f"물체 {text.split(' ')[0]}", mark=f"new-{key}", hard=hard, add=controls.add)
                angle, width, length, height = fields["angle"], fields["width"], fields["length"], fields["height"]
                height.number.tooltip(HEIGHT_HINT)
                need_text = ui.label("").classes("page-body text-negative").mark("height-needed")
                apply_button = lock(ui.button("고른 물체에 이 높이", on_click=controls.guard(lambda: apply_height(), needs=[height]))
                                            .props("outline no-caps dense").mark("apply-height"), needs=[height])
            with ui.card().classes("w-full gap-2"):
                ui.label("고른 물체 조금씩").classes("card-title")

                def nudge(dx: float, dy: float, dangle: float) -> None:
                    if state["selected"] and controls.allowed:
                        backend.nudge_object(state["selected"], dx, dy, dangle)
                        refresh_table()

                nudge_pad(nudge, add=lock)
                ui.label("표에서 물체를 고르고 누르세요. 누르고 있으면 계속 움직입니다").classes("page-body")
            if backend.task_running():
                ui.label("작업 실행 중에는 다음 스캔부터 반영됩니다").classes("page-body")

    table = ui.table(rows=rows(), columns=columns, row_key="id", selection="single", on_select=selected_changed).props('flat bordered dense no-data-label="물체가 없습니다. 위 작업대를 클릭해 놓으세요"').classes("w-full").mark("object-table")

    def tick() -> None:
        controls.refresh()
        table.rows = rows()
        remove_button.enabled = bool(controls.allowed and state["selected"] and not locked)
        apply_button.enabled = bool(not locked and controls.allowed and state["selected"] and (height.value or 0) > 0 and controls.valid([height]))
        needed = sorted(backend.height_needed())  # 결정 0052: 수직으로 집는데 높이를 몰라 집지 않은 물체 (REQ-057)
        need_text.text = f"{', '.join(needed)}: {MOTION_TEXT['height_required']}. 표에서 고르고 높이를 넣은 뒤 [고른 물체에 이 높이]" if needed else ""
        need_text.visible = bool(needed)
        height.set_error(MOTION_TEXT["height_required"] if needed else None)

    ui.timer(0.5, tick)


from . import register

register("manual", "수동 입력", "/input", page, mini_view)
