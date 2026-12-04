"""건강 값을 상태 루프가 읽어 컨트롤러에 넘긴다(health_fed): 제어 루프가 버스를 읽지 않아 중계에서 Goal 쓰기가 멈추지 않는다(12-03)."""
import time

from so101_studio.arm import motion
from so101_studio.arm.motion import MotionController
from so101_studio.arm.sim_driver import SimDriver


class CountingDriver(SimDriver):
    reads = 0

    def read_health(self):
        self.reads += 1
        return super().read_health()


def wait_until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        time.sleep(0.02)
    return cond()


def hot(d):
    h = SimDriver.read_health(d)
    h["temperature_c"]["elbow_flex"] = 70
    return h


def test_controller_uses_the_fed_health_and_does_not_read_the_driver():
    d = CountingDriver()
    c = MotionController(d)
    c.health_fed = True
    time.sleep(0.4)
    assert d.reads <= 1 and c.state != "fault"  # 시작하며 한 번 읽을 수 있다. 그 뒤로는 넘겨 주는 값이 없어도 직접 읽지 않는다(오래 안 올 때만)
    # 과열은 연속 3번 읽어야 fault: 상태 루프처럼 계속 넘긴다
    wait_until(lambda: (c.feed_health(hot(d)), c.state == "fault")[1])
    c.close()
    assert c.state == "fault" and c.fault == "overheat:elbow_flex" and d.reads <= 1


def test_controller_reads_the_driver_itself_when_the_feed_goes_stale(monkeypatch):
    monkeypatch.setattr(motion, "HEALTH_STALE_S", 0.2)
    d = CountingDriver()
    c = MotionController(d)
    c.health_fed = True
    ok = wait_until(lambda: d.reads >= 2)  # 시작 읽기 한 번 + 넘겨 주는 값이 끊긴 뒤 직접 읽기
    c.close()
    assert ok  # 상태 루프가 멈춰도 과열·과부하 감시는 이어진다
