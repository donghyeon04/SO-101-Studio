"""ESP32 페이지 [팔 센서 보정] 탭(gui-spec 12.13 PR3): A0·A1을 장치 작업으로 돌리고, 사람 대기는 [놓았음]/[그만]·E-STOP이 푼다."""

import asyncio
import threading
import time

import pytest

pytest.importorskip("nicegui")

from nicegui.testing import user_simulation

from so101_studio.gui import app as gui_app
from so101_studio.gui.backend import DEVICE_JOB_TEXT
from so101_studio.perception.ultrasonic import truth


@pytest.fixture
def us_sim(backend, tmp_path, monkeypatch):
    monkeypatch.setattr(truth, "ROOT", tmp_path / "truth")
    assert backend.select_perception("sim") is None
    yield backend
    backend.owner = None
    assert backend.select_perception("manual") is None


def _wait(cond, timeout_s=60.0):
    t_end = time.monotonic() + timeout_s
    while not cond() and time.monotonic() < t_end:
        time.sleep(0.1)
    return cond()


def test_run_check_refuses_in_manual_and_bad_obj(backend):
    assert "초음파로" in backend.run_check("a1")
    assert "폭 = 길이" in backend.run_check("a0", "10x20x40")
    assert backend._device_job is None


def test_a1_waits_for_placement_and_estop_releases_the_lock(us_sim):
    """A1 첫 회에서 사람을 기다리는 동안 장치 작업 잠금이 걸리고, E-STOP이 기다림을 풀어 미완료로 끝나며 잠금이 풀린다."""
    backend = us_sim
    out: dict = {}
    th = threading.Thread(target=lambda: out.setdefault("r", backend.run_check("a1")), daemon=True)
    th.start()
    try:
        assert _wait(lambda: backend._check_wait is not None), backend.check_lines
        assert backend.move_lock() == DEVICE_JOB_TEXT.format("정답 기록 A1")
        assert backend._check_wait["item"]["n"] == 1
    finally:
        backend.estop()
        th.join(30)
        backend.arm.ctl.resume()
    r = out["r"]
    assert isinstance(r, dict) and "미완료(0/12회)" in r["summary"], r
    assert backend._device_job is None and backend.move_lock() is None and backend._check_wait is None


def test_stop_during_a0_ends_it_before_the_next_round(us_sim, monkeypatch):
    """A0 2~5회는 첫 회 막대를 다시 쓰지만, [정지] 뒤에는 다음 회로 가지 않는다(place가 None)."""
    from so101_studio.service import check_test

    backend = us_sim
    seen = []

    def fake_run(arm, src, sub, place, **kw):
        for item in check_test.a0_plan():
            t = place(item)
            seen.append(t is not None)
            if t is None:
                break
            if item["n"] == 2:
                backend.stop_task()
        return {"res": [], "summary": "A0: 미완료(ok 0/5회)", "dir": "x", "a0": {"state": "incomplete"}}

    monkeypatch.setattr(check_test, "run_check_test", fake_run)
    th = threading.Thread(target=lambda: backend.run_check("a0"), daemon=True)
    th.start()
    assert _wait(lambda: backend._check_wait is not None)
    backend.check_answer(True)
    th.join(30)
    assert seen == [True, True, False] and backend._device_job is None


def test_save_a0_rewrites_one_line_and_keeps_the_comment(us_sim, tmp_path):
    backend = us_sim
    cfg = tmp_path / "ultrasonic.yaml"
    cfg.write_text("a: 1\narm_sensor_offset_mm: {x: 0.0, y: 66.5, z: 92.0}   # 주석은 남는다\nb: 2\n", encoding="utf-8")
    backend.us_config_path = cfg
    try:
        src = backend.perception_source
        backend._a0_pending = (src, {"state": "fix", "new_offset": {"x": 1.5, "y": 62.5, "z": 94.0}})
        assert backend.save_a0() is None
        assert cfg.read_text(encoding="utf-8") == "a: 1\narm_sensor_offset_mm: {x: 1.5, y: 62.5, z: 94}   # 주석은 남는다\nb: 2\n"
        assert dict(src.cfg.arm_sensor_offset_mm) == {"x": 1.5, "y": 62.5, "z": 94.0}
        assert not backend.a0_local_override()
        (tmp_path / "ultrasonic.local.yaml").write_text("arm_sensor_offset_mm: {x: 0, y: 0, z: 0}\n", encoding="utf-8")
        assert backend.a0_local_override()
        assert "고칠 값" in backend.save_a0()  # 한 번 저장하면 다시 A0를 돌려야 한다
    finally:
        from pathlib import Path

        backend.us_config_path = Path("config/ultrasonic.yaml")


def test_save_a0_on_the_real_source_writes_the_real_only_line(us_sim, tmp_path):
    """#700: 실물 소스는 arm_sensor_offset_real_mm이 덮으므로 A0 고칠 값도 그 줄에 쓴다(가상 줄은 그대로)."""
    backend = us_sim
    cfg = tmp_path / "ultrasonic.yaml"
    cfg.write_text("arm_sensor_offset_mm: {x: 0.0, y: 66.5, z: 92.0}\narm_sensor_offset_real_mm: {y: -66.5}   # 실물\n", encoding="utf-8")
    backend.us_config_path, kind = cfg, backend.perception_kind
    backend.perception_kind = "real"
    try:
        backend._a0_pending = (backend.perception_source, {"state": "fix", "new_offset": {"x": 1.5, "y": -70.0, "z": 94.0}})
        assert backend.save_a0() is None
        assert cfg.read_text(encoding="utf-8") == "arm_sensor_offset_mm: {x: 0.0, y: 66.5, z: 92.0}\narm_sensor_offset_real_mm: {x: 1.5, y: -70, z: 94}   # 실물\n"
        (tmp_path / "ultrasonic.local.yaml").write_text("arm_sensor_offset_mm: {x: 0, y: 0, z: 0}\n", encoding="utf-8")
        assert not backend.a0_local_override()  # 가상 줄만 덮는 local은 실물 저장을 가리지 않는다
    finally:
        from pathlib import Path

        backend.perception_kind = kind
        backend.us_config_path = Path("config/ultrasonic.yaml")


def test_check_tab_shows_where_to_place_and_quit_ends_the_run(us_sim):
    """[A1 시작] → 확인 창 → 놓을 자리 줄 → [그만] → 미완료 결과."""
    backend = us_sim

    async def go():
        async with user_simulation(gui_app.make_root(backend)) as user:
            await user.open("/esp32")
            user.find(marker="esp-tab-check").click()
            await asyncio.sleep(0.4)  # 단추는 0.25초 타이머로 켜진다
            user.find(marker="chk-a1").click()
            await user.should_see(marker="chk-confirm", retries=30)
            await asyncio.sleep(0.3)
            user.find(marker="chk-confirm-go").click()
            for _ in range(200):
                await asyncio.sleep(0.2)
                if backend._check_wait is not None:
                    break
            await user.should_see(marker="chk-place", content="1회: S1", retries=30)
            await asyncio.sleep(0.4)
            user.find(marker="chk-quit").click()
            await user.should_see(marker="chk-result", content="미완료", retries=100)

    try:
        asyncio.run(go())
    finally:
        backend._cancel_check()
