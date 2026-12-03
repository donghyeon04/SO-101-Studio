"""ESP32 센서 보드 페이지 (REQ-028). 가상 ESP32로 연결·hello·sync와 화면 값을 본다."""

import asyncio
import time

import pytest

pytest.importorskip("nicegui")

from nicegui.testing import user_simulation

from so101_studio.gui import app as gui_app
from so101_studio.gui.pages import esp32


def test_sim_board_connects_and_logs_both_directions():
    board = esp32.Board()
    board.connect(esp32.SIM_PORT, 921600)
    try:
        assert board.error is None and board.connected
        assert board.hello["fw"] and board.hello["k"] == ["r", "a"]
        assert board.sync_error_ms() is not None and board.sync_error_ms() < 2.0
        ways = {(way, text.split('"')[3]) for _, way, text in board.lines}  # 첫 키의 값: cmd 또는 t
        assert {("→", "hello"), ("←", "hello"), ("→", "sync"), ("←", "sync")} <= ways
    finally:
        board.disconnect()
    assert not board.connected


def _wait_done(board, timeout_s=8.0):
    t_end = time.monotonic() + timeout_s
    while not board.job["done"] and time.monotonic() < t_end:
        time.sleep(0.05)
    return board.job


def test_sim_board_sets_driver_and_collects_test_commands_until_end_line():
    """12.13 시험 탭: 연결하면 서보 구동을 설정에 맞추고, sweep은 end까지·once는 done까지 모은다."""
    cfg = esp32.load_config()
    board = esp32.Board()
    board.connect(esp32.SIM_PORT, 921600)
    try:
        assert board.error is None and board.hello["servo"] == cfg.servo.driver
        board.servo(45)
        assert any(way == "→" and '"servo"' in text and '"deg": 45' in text for _, way, text in board.lines)
        board.sweep(cfg)
        assert board.busy
        assert any(way == "→" and '"gap"' in text and f'"ms": {cfg.radar_gap_ms}' in text for _, way, text in board.lines)
        job = _wait_done(board)
        s = cfg.radar.sweep
        assert job["done"] and not board.busy
        assert esp32.sweep_series(job["msgs"])["sweep"]["angles"] == list(range(s.from_deg, s.to_deg + 1, s.step_deg))  # 한 방향, 되돌아오지 않음
        board.once("ra", cfg)
        job = _wait_done(board)
        assert job["done"] and [r["name"] for r in esp32.once_rows(job["msgs"])] == ["레이더", "팔 센서"]
        assert all(r["count"].endswith("/5") for r in esp32.once_rows(job["msgs"]))
    finally:
        board.disconnect()


def test_test_commands_refuse_when_disconnected():
    board = esp32.Board()
    with pytest.raises(esp32.UltrasonicLinkError):
        board.servo(90)
    with pytest.raises(esp32.UltrasonicLinkError):
        board.once("r", esp32.load_config())


def test_once_rows_median_ignores_no_echo():
    msgs = [{"t": "r", "d": d} for d in (120, None, 118, 125, None)]
    assert esp32.once_rows(msgs) == [{"name": "레이더", "values": "120, —, 118, 125, —", "median": "120 mm", "count": "3/5"}]


def test_bad_port_shows_reason_and_stays_disconnected():
    board = esp32.Board()
    board.connect("COM_NOT_THERE", 921600)
    assert board.error and not board.connected and board.link is None


def test_sensor_rows_show_last_values_and_servo_angle():
    board = esp32.Board()
    board.hello = {"t": "hello", "fw": "0.2", "servo": "pwm", "k": ["r", "a"]}
    board.last = {"r": {"t": "r", "a": 86, "d": None, "t_ns": time.perf_counter_ns()}}
    rows = esp32.sensor_rows(board)
    assert [(r["name"], r["value"]) for r in rows] == [("레이더", "응답 없음"), ("팔 센서", "측정 전"), ("서보 (pwm)", "86°")]


def test_page_shows_disconnected_state_and_runs_sensor_once(backend):
    """연결 안 됨 상태를 보이고, 가상 ESP32로 [연결] → 시험 탭 [센서 한 번]이 결과 표까지 이어진다(12.13 PR1)."""
    backend.owner = None  # 처음 붙은 브라우저(이 시험)가 조작권을 가져간다

    async def go():
        async with user_simulation(gui_app.make_root(backend)) as user:
            await user.open("/esp32")
            await user.should_see(marker="esp-state", content="연결 안 됨")
            await user.should_see(marker="esp-fw", content="펌웨어 모름")
            user.find(marker="esp-tab-test").click()
            await user.should_see(marker="esp-job", content="아직 없습니다")
            await user.should_see(marker="esp-sweep")
            board = esp32.board_of(backend)
            try:
                await asyncio.sleep(0.4)  # 단추는 0.25초 타이머로 켜진다(꺼진 단추는 눌러도 아무 일 없음)
                user.find(marker="esp-connect").click()
                for _ in range(100):
                    if board.connected:
                        break
                    await asyncio.sleep(0.05)
                assert board.connected, board.error
                await user.should_see(marker="esp-state", content="연결됨")
                await asyncio.sleep(0.4)
                user.find(marker="esp-once").click()
                await user.should_see(marker="esp-job", content="끝 (10줄)", retries=100)
                await user.should_see("레이더")
            finally:
                board.disconnect()

    try:
        asyncio.run(go())
    finally:
        backend.owner = None


def test_baseline_tab_measures_with_confirm_then_writes(backend):
    """12.13 PR2 화면: 수동 인식이면 안내만, 초음파(가상)이면 [기준값 재기] → 확인 창 → 결과 줄 → [이 기준값 쓰기]."""
    backend.owner = None

    async def go():
        async with user_simulation(gui_app.make_root(backend)) as user:
            await user.open("/esp32")
            user.find(marker="esp-tab-baseline").click()
            await user.should_see(marker="base-note", content="지금 인식은 수동")
            assert await asyncio.to_thread(backend.select_perception, "sim") is None
            await asyncio.sleep(0.4)
            user.find(marker="base-measure").click()
            await user.should_see(marker="base-confirm", retries=30)
            await asyncio.sleep(0.3)  # 확인 창을 기다리기 시작한 뒤에 누른다
            user.find(marker="base-confirm-go").click()
            for _ in range(240):  # 가상 팔 이동 + 4바퀴, 다른 시험과 같이 돌면 수십 초
                await asyncio.sleep(0.5)
                if not backend._device_job:
                    break
            await user.should_see(marker="base-state", content="개 각도", retries=30)
            old = backend.perception_source.baseline
            await asyncio.sleep(0.4)
            user.find(marker="base-write").click()
            await user.should_see("기준값을 바꿨습니다", retries=30)
            assert backend.perception_source.baseline is not old

    try:
        asyncio.run(go())
    finally:
        backend.owner = None
        assert backend.select_perception("manual") is None
