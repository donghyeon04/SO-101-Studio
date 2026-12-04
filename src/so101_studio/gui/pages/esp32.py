"""ESP32 센서 보드 페이지 (REQ-028, gui-spec 3절·12.13, ultrasonic-spec 7절): 포트와 연결 상태, 펌웨어 버전, 센서 2개와 서보 상태,
시계 맞추기 오차, 최근 JSON 메시지. 연결은 hello·driver·sync만 보낸다. [시험] 탭은 레이더 서보를 움직인다(팔은 움직이지 않는다)."""

import threading
import time
from collections import deque
from weakref import WeakKeyDictionary

from nicegui import run, ui

from ...core.ports import list_serial_ports
from ...perception.ultrasonic.fake_esp32 import FakeESP32
from ...perception.ultrasonic.link import Link, UltrasonicLinkError, open_transport
from ...perception.ultrasonic.model import RealClock, load_config
from ..sensors.ultrasonic_view import chart_options
from .common import Controls

SIM_PORT = "가상 ESP32"
KEEP = 50  # 최근 메시지 줄 수
POLL_S = 0.05
SENSOR_NAMES = {"r": "레이더", "a": "팔 센서"}
JOB_END = {"sweep": "end", "once": "done"}  # 시험 명령마다 메시지를 모으기를 끝내는 줄
JOB_TIMEOUT_S = 30  # 끝 줄이 안 오면(펌웨어 문제) 이만큼 뒤 단추를 다시 켠다
ONCE_KINDS = {"r": "레이더", "a": "팔 센서", "ra": "둘 다"}


class Tap:
    """전송 계층을 감싸 오가는 줄을 기록한다(Link는 sync 응답과 JSON이 아닌 줄을 버린다)."""

    def __init__(self, tx, lines: deque):
        self.tx, self.lines = tx, lines

    def write(self, line: str) -> None:
        self.tx.write(line)
        self.lines.append((time.time(), "→", line.strip()))

    def readlines(self) -> list[str]:
        out = self.tx.readlines()
        self.lines.extend((time.time(), "←", s.strip()) for s in out)
        return out

    def close(self) -> None:
        getattr(self.tx, "close", lambda: None)()


class Board:
    """페이지를 떠나도 연결이 남도록 백엔드마다 하나. 읽기 스레드가 Link.poll을 돌린다.
    shortcut: 작업 실행이 같은 포트를 쓰면(REQ-025) 여기서 먼저 끊어야 한다, 실제 연결이 붙을 때 Studio와 연결을 나눠 쓴다."""

    def __init__(self):
        self.lines: deque = deque(maxlen=KEEP)
        self.port: str | None = None
        self.hello: dict | None = None
        self.error: str | None = None
        self.last: dict[str, dict] = {}  # 센서별 마지막 측정
        self.link: Link | None = None
        self.job: dict | None = None  # 시험 명령 하나: kind, msgs(센서 줄), done, t0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def connected(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def busy(self) -> bool:
        j = self.job
        return bool(j and not j["done"] and time.monotonic() - j["t0"] < JOB_TIMEOUT_S)

    def _start(self, kind: str, **msg) -> None:
        """sweep은 end까지, once는 done까지 오는 센서 줄을 job에 모은다(12.13 포트 주인)."""
        if not self.connected:
            raise UltrasonicLinkError("ESP32가 연결되어 있지 않습니다")
        self.job = {"kind": kind, "msgs": [], "done": False, "t0": time.monotonic()}
        self.link.send(**msg)

    def servo(self, deg: int) -> None:
        if not self.connected:
            raise UltrasonicLinkError("ESP32가 연결되어 있지 않습니다")
        self.link.send(cmd="servo", deg=int(deg))

    def sweep(self, cfg) -> None:
        """한 방향 한 바퀴(sweeps 1, 되돌아오지 않음), 간격은 radar_gap_ms."""
        s = cfg.radar.sweep
        self.link.send(cmd="gap", ms=cfg.radar_gap_ms)  # 실행과 같은 회전 간격(결정 0084)
        self._start("sweep", cmd="sweep", sweeps=1, bounce=False, max_mm=cfg.radar.max_mm, **{"from": s.from_deg, "to": s.to_deg, "step": s.step_deg})

    def once(self, k: str, cfg, n: int = 5) -> None:
        self._start("once", cmd="once", k=k, n=n, max_mm=cfg.radar.max_mm)

    def sync_error_ms(self) -> float | None:
        """시계 차이의 오차 상한 = 왕복 시간의 절반(7절)."""
        rtt = self.link.sync_rtt_ns if self.link else None
        return None if rtt is None else rtt / 2e6

    def connect(self, port: str, baud: int) -> None:
        """hello를 0.5초마다 다시 보내 최대 5초 기다린 뒤 sync. 실패하면 포트를 닫고 error에 이유를 남긴다."""
        self.disconnect()
        self.error, self.hello, self.last, self.job = None, None, {}, None
        self.lines.clear()
        tx = None
        try:
            cfg = load_config()
            tx = Tap(FakeESP32(RealClock(), [], cfg) if port == SIM_PORT else open_transport(port, baud), self.lines)  # 팔이 esp32: 중계면 그 포트를 나눠 쓴다
            self.link = Link(tx)
            for _ in range(10):
                self.link.send(cmd="hello")
                try:
                    self.hello = self.link.wait_for("hello", 0.5)
                    break
                except UltrasonicLinkError:
                    continue
            else:
                raise UltrasonicLinkError("hello 응답 없음(5초): 포트·케이블·펌웨어를 확인하세요")
            want = cfg.servo.driver
            if self.hello.get("servo") != want:  # UltrasonicSource.connect와 같이 서보 구동을 설정에 맞춘다(펌웨어는 켤 때마다 pwm)
                self.link.send(cmd="driver", name=want)
                self.hello = self.link.wait_for("hello", 1.0)
                if self.hello.get("servo") != want:
                    raise UltrasonicLinkError(f"펌웨어가 서보 구동 {want!r}를 지원하지 않습니다(hello servo={self.hello.get('servo')!r}): 펌웨어를 올리세요")
            self.link.sync()
        except Exception as e:  # noqa: BLE001  포트 열기 실패도 화면에 보여 준다
            self.error = str(e)
            if tx:
                tx.close()
            self.link = None
            return
        self.port = port
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(tx,), daemon=True, name="esp32-page")
        self._thread.start()

    def _run(self, tx) -> None:
        try:
            while not self._stop.is_set():
                for m in self.link.poll():
                    job = self.job
                    if job and not job["done"]:
                        if m.get("t") in SENSOR_NAMES:
                            job["msgs"].append(m)
                        elif m.get("t") == JOB_END[job["kind"]]:
                            job["done"] = True
                    if m.get("t") in SENSOR_NAMES:
                        self.last[m["t"]] = m
                    elif m.get("t") == "err":
                        self.error = m.get("msg", "")
                time.sleep(POLL_S)
        except UltrasonicLinkError as e:
            self.error = str(e)
        except Exception as e:  # noqa: BLE001  예상 못 한 줄(부팅 잡음 등)로 스레드가 조용히 죽지 않게 화면에 보인다
            self.error = f"읽기 중 오류로 멈췄습니다: {e!r}"
        finally:
            tx.close()

    def disconnect(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(1.0)
        self._thread = None


_boards: WeakKeyDictionary = WeakKeyDictionary()


def board_of(backend) -> Board:
    board = _boards.setdefault(backend, Board())
    backend.esp_board = board  # select_perception("real")이 이 연결이 열려 있으면 거부한다(같은 포트를 둘이 읽지 않게)
    return board


def port_options(sim: bool) -> list[str]:
    return ([SIM_PORT] if sim else []) + [p["device"] for p in list_serial_ports()]


def sensor_rows(board: Board) -> list[dict]:
    kinds = (board.hello or {}).get("k", [])
    rows = []
    for k in kinds:
        m = board.last.get(k)
        d = "" if m is None else "응답 없음" if m.get("d") is None else f'{m["d"]} mm'
        rows.append({"name": SENSOR_NAMES.get(k, k), "value": d or "측정 전", "age": "" if m is None else f'{(time.perf_counter_ns() - m["t_ns"]) / 1e9:.1f}초 전'})
    servo = (board.hello or {}).get("servo")
    if servo:
        a = board.last.get("r", {}).get("a")
        rows.append({"name": f"서보 ({servo})", "value": "각도 모름" if a is None else f"{a}°", "age": ""})
    return rows


def once_rows(msgs: list[dict]) -> list[dict]:
    """[센서 한 번] 결과: 센서마다 잰 값과 중앙값(응답 없음은 —)."""
    rows = []
    for k, name in SENSOR_NAMES.items():
        ds = [m.get("d") for m in msgs if m.get("t") == k]
        if not ds:
            continue
        ok = sorted(d for d in ds if d is not None)
        rows.append({"name": name, "values": ", ".join("—" if d is None else str(d) for d in ds),
                     "median": f"{ok[len(ok) // 2]} mm" if ok else "응답 없음", "count": f"{len(ok)}/{len(ds)}"})
    return rows


def sweep_series(msgs: list[dict]) -> dict:
    """[한 방향 한 바퀴] 결과를 chart_options가 받는 모양으로."""
    rs = [m for m in msgs if m.get("t") == "r"]
    return {"sweep": {"angles": [m["a"] for m in rs], "d": [m.get("d") for m in rs]}, "baseline": {}}


def baseline_chart(cfg, res: dict) -> dict:
    """방금 잰 기준값(선)과 지금 기준값(점선)."""
    new = sorted(res["d"].items())
    return chart_options(cfg, {"sweep": {"angles": [a for a, _ in new], "d": [d for _, d in new]}, "baseline": res["old_d"]})


def baseline_text(res: dict) -> str:
    diff = res["diff"]
    unstable = res["unstable"]
    text = f'{res["angles"]}개 각도, 불안정 {len(unstable)}개' + (f' ({", ".join(f"{a}°" for a in unstable)})' if unstable else "")
    if diff is None:
        return text + " · 지금 기준값 없음"
    big = "" if diff["max_mm"] is None else f', 가장 큰 차이 {diff["max_mm"]:.0f}mm'
    return text + f' · 지금 기준값과 {diff["angles"]}개 각도 비교{big}, 20mm 넘는 각도 {diff["over20"]}개'


def baseline_panel(backend, controls, cfg):
    """[레이더 기준값] 탭(gui-spec 12.13): 기준값 재기(팔이 움직임) → 결과 확인 → [이 기준값 쓰기], probe. 돌려준 함수를 화면 타이머가 부른다."""
    last: dict = {"res": None}
    ui.label("작업 공간에서 인식을 초음파(가상·실물)로 고른 뒤 씁니다. 재는 동안 조그·작업 시작·연결 바꾸기는 막힙니다.").classes("page-body")
    note = ui.label("").classes("page-body text-warning").mark("base-note")

    with ui.dialog() as confirm, ui.card().classes("gap-2").mark("base-confirm"):
        ui.label("판을 비웠나요? 팔이 레이더 비킴 자세로 갑니다(속도 30% 이하).").classes("page-body")
        ui.label("팔이 움직입니다. 전원 스위치 옆에 계세요.").classes("page-body text-negative")
        with ui.row().classes("gap-2 justify-end w-full"):
            ui.button("취소", on_click=confirm.close).props("flat no-caps")
            ui.button("재기", on_click=lambda: confirm.submit(True)).props("no-caps").mark("base-confirm-go")

    async def measure() -> None:
        if not await confirm:
            return
        state.text = "재는 중… (팔 이동 + 레이더 4바퀴)"
        res = await run.io_bound(backend.measure_baseline)
        if isinstance(res, str):
            state.text = ""
            ui.notify(res, type="warning")
            return
        last["res"] = res
        state.text = baseline_text(res)
        chart.options.clear()
        chart.options.update(baseline_chart(cfg, res))
        chart.update()

    async def write() -> None:
        why = backend.write_baseline()
        ui.notify(why or "기준값을 바꿨습니다", type="warning" if why else "positive")
        if not why:
            last["res"] = None

    async def probe() -> None:
        try:
            angles = [int(a) for a in (angles_in.value or "").replace(" ", "").split(",") if a]
        except ValueError:
            ui.notify("각도는 쉼표로 나눈 정수로 적으세요(예: 74,90,106)", type="warning")
            return
        res = await run.io_bound(backend.probe_radar, angles)
        if isinstance(res, str):
            ui.notify(res, type="warning")
            return
        probe_out.clear()
        with probe_out:
            for line in res:
                ui.label(line).classes("log-line")

    with ui.row().classes("w-full items-start gap-4"):
        with ui.card().classes("gap-1"):
            ui.label("빈 작업대 기준값").classes("card-title")
            measure_button = controls.add(ui.button("기준값 재기", on_click=controls.guard(measure)).props("no-caps").mark("base-measure"))
            write_button = controls.add(ui.button("이 기준값 쓰기", on_click=controls.guard(write)).props("outline no-caps").mark("base-write"))
            ui.label("[이 기준값 쓰기]를 눌러야 기준값 파일이 바뀝니다").classes("stat-label")
        with ui.card().classes("flex-1 gap-1"):
            ui.label("결과").classes("card-title")
            state = ui.label("").classes("page-body").mark("base-state")
        with ui.card().classes("gap-1"):
            ui.label("probe (팔은 움직이지 않음)").classes("card-title")
            angles_in = ui.input("각도", value="74,90,106").props("outlined dense").classes("w-40").mark("base-probe-angles")
            probe_button = controls.add(ui.button("probe", on_click=controls.guard(probe)).props("outline no-caps").mark("base-probe"))
            probe_out = ui.column().classes("gap-0").mark("base-probe-out")
    chart = ui.echart(chart_options(cfg, {"sweep": None, "baseline": {}})).classes("w-full h-64").mark("base-chart")

    def refresh() -> None:
        us = backend.perception_source is not backend.source
        job = backend._device_job
        note.text = "" if us else "지금 인식은 수동입니다. 작업 공간에서 초음파(가상·실물)로 바꾸세요"
        if job:
            note.text = f"{job} 중입니다"
        ok = controls.allowed and us and not job
        measure_button.enabled = probe_button.enabled = ok
        write_button.enabled = ok and last["res"] is not None

    return refresh


def place_text(item: dict) -> str:
    """놓을 자리 한 줄: 회·자리·좌표·방향·크기."""
    t = item["truth"]
    ang = "방향 상관없음" if t["angle_deg"] is None else f'긴 축 {t["angle_deg"]:g}°'
    return (f'{item["n"]}회: {item["spot"]} ({t["x_mm"]:g}, {t["y_mm"]:g})에 '
            f'{t["width_mm"]:g}x{t["length_mm"]:g}x{t["height_mm"]:g} 물체, {ang}. 손을 뺀 뒤 [놓았음]')


def check_panel(backend, controls):
    """[팔 센서 보정] 탭(gui-spec 12.13 PR3): A0(S1 막대 5회 → 고칠 값 → [이 값 저장])·A1(3자리×4방향 12회, 회마다 [놓았음]/[그만])."""
    last: dict = {"res": None, "lines": 0}
    ui.label("작업 공간에서 인식을 초음파(가상·실물)로 고른 뒤 씁니다. 회마다 물체를 놓고 [놓았음]을 누르면 팔이 센서로 확인합니다(속도 30% 이하). "
             "확인 동작 중에는 상단 [정지]·E-STOP을 씁니다.").classes("page-body")
    note = ui.label("").classes("page-body text-warning").mark("chk-note")

    with ui.dialog() as confirm, ui.card().classes("gap-2").mark("chk-confirm"):
        confirm_text = ui.label("").classes("page-body")
        ui.label("팔이 움직입니다. 전원 스위치 옆에 계세요.").classes("page-body text-negative")
        with ui.row().classes("gap-2 justify-end w-full"):
            ui.button("취소", on_click=confirm.close).props("flat no-caps")
            ui.button("시작", on_click=lambda: confirm.submit(True)).props("no-caps").mark("chk-confirm-go")

    async def start(sub: str) -> None:
        confirm_text.text = ("A0: S1 (189, 169)에 막대 하나를 세우고 같은 자리를 5번 연속 확인합니다." if sub == "a0"
                             else "A1: 3자리 × 4방향 12회. 회마다 놓을 자리를 보여 줍니다.")
        if not await confirm:
            return
        last["res"] = None
        result.text = "도는 중…"
        kw = {} if sub == "a0" else {"seed": int(seed.value or 0), "offset": float(offset.value or 30), "reps": int(reps.value or 1)}
        res = await run.io_bound(backend.run_check, sub, (a0_obj if sub == "a0" else a1_obj).value or None, **kw)
        if isinstance(res, str):
            result.text = ""
            ui.notify(res, type="warning")
            return
        last["res"] = res
        result.text = f'{res["summary"]}\n기록: {res["dir"]}'

    async def save() -> None:
        why = backend.save_a0()
        if why:
            ui.notify(why, type="warning")
            return
        over = backend.a0_local_override()
        ui.notify("arm_sensor_offset_mm을 저장했습니다" + (" (ultrasonic.local.yaml의 같은 키가 이 값을 덮습니다)" if over else ""),
                  type="warning" if over else "positive")

    with ui.row().classes("w-full items-start gap-4"):
        with ui.card().classes("gap-1"):
            ui.label("A0 센서 오프셋 (8.7)").classes("card-title")
            a0_obj = ui.input("막대 폭x길이x높이", value="10x10x40").props("outlined dense").classes("w-44").mark("chk-a0-obj")
            a0_button = controls.add(ui.button("A0 시작", on_click=controls.guard(lambda: start("a0"))).props("no-caps").mark("chk-a0"))
            save_button = controls.add(ui.button("이 값 저장", on_click=controls.guard(save)).props("outline no-caps").mark("chk-a0-save"))
            ui.label("고칠 값이 나오면 [이 값 저장]으로 config/ultrasonic.yaml 한 줄을 바꿉니다").classes("stat-label")
        with ui.card().classes("gap-1"):
            ui.label("A1 정답 기록 (8.6)").classes("card-title")
            a1_obj = ui.input("물체 폭x길이x높이", value="40x80x40").props("outlined dense").classes("w-44").mark("chk-a1-obj")
            with ui.row().classes("gap-2"):
                offset = ui.number("후보 오프셋 mm", value=30, min=0, max=60).props("outlined dense").classes("w-28")
                seed = ui.number("seed", value=0, min=0, precision=0).props("outlined dense").classes("w-20")
                reps = ui.number("묶음", value=1, min=1, max=5, precision=0).props("outlined dense").classes("w-20")
            a1_button = controls.add(ui.button("A1 시작", on_click=controls.guard(lambda: start("a1"))).props("no-caps").mark("chk-a1"))
        with ui.card().classes("flex-1 gap-1"):
            ui.label("진행").classes("card-title")
            waiting = ui.label("").classes("page-body text-primary").mark("chk-place")
            with ui.row().classes("gap-2"):
                placed_button = controls.add(ui.button("놓았음", on_click=controls.guard(lambda: backend.check_answer(True))).props("no-caps").mark("chk-placed"))
                quit_button = controls.add(ui.button("그만", on_click=controls.guard(lambda: backend.check_answer(False))).props("outline no-caps").mark("chk-quit"))
            result = ui.label("").classes("page-body whitespace-pre-line").mark("chk-result")
            progress = ui.column().classes("gap-0").mark("chk-lines")

    def refresh() -> None:
        us = backend.perception_source is not backend.source
        job = backend._device_job
        note.text = (f"{job} 중입니다" if job else "" if us else "지금 인식은 수동입니다. 작업 공간에서 초음파(가상·실물)로 바꾸세요")
        ok = controls.allowed and us and not job
        a0_button.enabled = a1_button.enabled = ok
        res = last["res"]
        save_button.enabled = ok and bool(res and res["a0"] and res["a0"]["state"] == "fix")
        w = backend._check_wait
        waiting.text = place_text(w["item"]) if w else ""
        placed_button.enabled = quit_button.enabled = controls.allowed and w is not None
        lines = backend.check_lines
        if len(lines) != last["lines"]:
            last["lines"] = len(lines)
            progress.clear()
            with progress:
                for line in lines[-12:]:
                    ui.label(line).classes("log-line")

    return refresh


def build(backend, client_id: str, actions) -> None:
    board = board_of(backend)
    cfg = load_config()
    controls = Controls(backend, client_id)
    options = port_options(backend.real is None)

    async def connect() -> None:
        await run.io_bound(board.connect, port.value, cfg.baud)

    async def disconnect() -> None:
        board.disconnect()

    with actions:
        port = ui.select(options, value=board.port or (options[0] if options else None), label="포트").props("outlined dense").classes("w-48").mark("esp-port")
        connect_button = controls.add(ui.button("연결", on_click=controls.guard(connect)).props("no-caps").mark("esp-connect"))
        disconnect_button = controls.add(ui.button("끊기", on_click=controls.guard(disconnect)).props("outline no-caps").mark("esp-disconnect"))

    ui.label("연결은 hello·서보 구동(driver)·시계 맞추기(sync)만 보냅니다. [시험] 탭은 레이더 서보만, [레이더 기준값]·[팔 센서 보정] 탭은 팔도 움직입니다. "
             "작업 실행이 ESP32를 쓰기 전에는 [끊기]를 누르세요.").classes("page-body")
    with ui.tabs().classes("w-full").props("dense no-caps align=left") as tabs:
        status_tab = ui.tab("상태").mark("esp-tab-status")
        test_tab = ui.tab("시험").mark("esp-tab-test")
        base_tab = ui.tab("레이더 기준값").mark("esp-tab-baseline")
        check_tab = ui.tab("팔 센서 보정").mark("esp-tab-check")
    panels = ui.tab_panels(tabs, value=status_tab).classes("w-full")
    with panels, ui.tab_panel(test_tab).classes("p-0 gap-2"):
        s = cfg.radar.sweep

        async def do(fn, *a) -> None:
            try:
                await run.io_bound(fn, *a)
            except UltrasonicLinkError as e:
                ui.notify(str(e), type="warning")

        with ui.row().classes("w-full items-start gap-4"):
            with ui.card().classes("gap-1"):
                ui.label("레이더 서보").classes("card-title")
                deg = ui.number("각도 (°)", value=90, min=s.from_deg, max=s.to_deg, step=1, precision=0).props("outlined dense").classes("w-32").mark("esp-servo-deg")
                servo_button = controls.add(ui.button("서보 각도", on_click=controls.guard(lambda: do(board.servo, max(s.from_deg, min(s.to_deg, int(deg.value or 90))))))
                                            .props("no-caps").mark("esp-servo"))
                sweep_button = controls.add(ui.button("한 방향 한 바퀴", on_click=controls.guard(lambda: do(board.sweep, cfg))).props("outline no-caps").mark("esp-sweep"))
                ui.label(f"{s.from_deg}°~{s.to_deg}°, {s.step_deg}° 간격").classes("stat-label")
            with ui.card().classes("gap-1"):
                ui.label("센서 한 번 (5회)").classes("card-title")
                kind = ui.toggle(ONCE_KINDS, value="ra").props("no-caps").mark("esp-once-k")
                once_button = controls.add(ui.button("센서 한 번", on_click=controls.guard(lambda: do(board.once, kind.value, cfg))).props("outline no-caps").mark("esp-once"))
            with ui.card().classes("flex-1 gap-1"):
                ui.label("결과").classes("card-title")
                job_state = ui.label("아직 없습니다").classes("page-body").mark("esp-job")
                once_cols = [{"name": k, "label": label, "field": k, "align": "left"} for k, label in (("name", "센서"), ("values", "잰 값 (mm)"), ("median", "중앙값"), ("count", "응답"))]
                once_table = ui.table(rows=[], columns=once_cols, row_key="name").props("flat dense").classes("w-full").mark("esp-once-rows")
        sweep_chart = ui.echart(chart_options(cfg, sweep_series([]))).classes("w-full h-64").mark("esp-sweep-chart")
    with panels, ui.tab_panel(base_tab).classes("p-0 gap-2"):
        refresh_baseline = baseline_panel(backend, controls, cfg)
    with panels, ui.tab_panel(check_tab).classes("p-0 gap-2"):
        refresh_check = check_panel(backend, controls)
    job_seen: list = [None]
    with panels, ui.tab_panel(status_tab).classes("p-0 gap-2"), ui.row().classes("w-full items-start gap-4"):
        with ui.card().classes("gap-1"):
            ui.label("연결").classes("card-title")
            state = ui.label("").classes("page-body").mark("esp-state")
            firmware = ui.label("").classes("page-body").mark("esp-fw")
            sync = ui.label("").classes("page-body").mark("esp-sync")
        with ui.card().classes("flex-1 gap-1"):
            ui.label("센서와 서보").classes("card-title")
            columns = [{"name": k, "label": label, "field": k, "align": "left"} for k, label in (("name", "장치"), ("value", "마지막 값"), ("age", "언제"))]
            sensors = ui.table(rows=[], columns=columns, row_key="name").props('flat dense no-data-label="연결하면 센서와 서보 값이 나옵니다"').classes("w-full").mark("esp-sensors")
    ui.label(f"최근 메시지 ({KEEP}줄, 새 것이 위)").classes("card-title")
    with ui.scroll_area().classes("w-full log-area").mark("esp-lines"):
        lines = ui.column().classes("w-full gap-0")
    seen: list = [None]

    def redraw() -> None:
        controls.refresh()
        in_use = getattr(backend, "perception_kind", "manual") == "real"  # 작업 공간 초음파(실물)가 이 포트를 쓰는 중(12.11)
        connect_button.enabled = controls.allowed and bool(port.value) and not in_use
        disconnect_button.enabled = controls.allowed and board.connected
        state.text = ("작업 공간 초음파(실물)가 사용 중입니다" if in_use else (f"연결됨: {board.port}" if board.connected else "연결 안 됨")) + (f" · 오류: {board.error}" if board.error else "")
        firmware.text = f'펌웨어 {board.hello.get("fw", "?")}' if board.hello else "펌웨어 모름"
        err = board.sync_error_ms()
        sync.text = "시계 오차 모름" if err is None else f"시계 오차 ±{err:.2f} ms (목표 2 ms 이하)"
        if board.hello and not board.connected:
            firmware.text += " (지난 연결)"
            sync.text += " (지난 연결)"
        sensors.rows = sensor_rows(board)
        refresh_baseline()
        refresh_check()
        for b in (servo_button, sweep_button, once_button):
            b.enabled = controls.allowed and board.connected and not board.busy
        job = board.job
        key = None if job is None else (id(job), len(job["msgs"]), job["done"])
        if key != job_seen[0]:
            job_seen[0] = key
            n = len(job["msgs"]) if job else 0
            job_state.text = ("아직 없습니다" if job is None else
                              f'{"한 바퀴" if job["kind"] == "sweep" else "센서 한 번"}: ' + (f"끝 ({n}줄)" if job["done"] else f"받는 중 {n}줄" if board.busy else f"끝 줄이 오지 않았습니다 ({n}줄)"))
            if job and job["kind"] == "once":
                once_table.rows = once_rows(job["msgs"])
            if job and job["kind"] == "sweep":
                sweep_chart.options.clear()
                sweep_chart.options.update(chart_options(cfg, sweep_series(job["msgs"])))
                sweep_chart.update()
        recent = list(board.lines)
        key = (len(recent), recent[-1][0] if recent else 0)
        if key == seen[0]:
            return
        seen[0] = key
        lines.clear()
        with lines:
            if not recent:
                ui.label("아직 없습니다. 포트를 고르고 [연결]을 누르면 주고받은 메시지가 여기에 나옵니다").classes("page-body")
            for t, way, text in reversed(recent):
                ui.label(f'{time.strftime("%H:%M:%S", time.localtime(t))} {way} {text}').classes("log-line")

    redraw()
    ui.timer(0.25, redraw)

