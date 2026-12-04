"""팔 버스 ESP32 중계(결정 0082): 가상 ESP32의 가짜 서보로 진짜 lerobot 버스 코드를 돌린다. 하드웨어 없음."""
import json

import pytest

from so101_studio.arm import esp_bridge
from so101_studio.arm.driver import ArmDriver
from so101_studio.arm.esp_bridge import BridgeError, EspHub, packet_allowed
from so101_studio.arm.fake_bus import FakeBusTransport


def pkt(i, inst, *params):
    body = bytes([i, len(params) + 2, inst, *params])
    return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])


@pytest.fixture
def drv():
    d = ArmDriver()
    d.connect("esp32:fake", "esp-test")  # 보정 파일이 없어 읽기 전용(locked)으로 연결된다
    yield d
    d.disconnect()
    assert not esp_bridge._HUBS


def fake(d) -> FakeBusTransport:
    return d._robot.bus.port_handler.hub.tx


def test_rules():
    assert packet_allowed(pkt(1, 2, 56, 2))
    assert packet_allowed(pkt(0xFE, 0x83, 42, 2, 1, 0, 8))
    assert not packet_allowed(pkt(1, 6))  # RESET
    assert not packet_allowed(pkt(1, 3, 5, 9))  # ID 쓰기
    assert not packet_allowed(pkt(1, 3, 6, 0))  # baud 쓰기
    assert not packet_allowed(pkt(1, 3, 4, 1, 2))  # 4~5를 덮는 쓰기
    assert not packet_allowed(pkt(7, 2, 56, 2))  # 팔 밖 ID
    assert not packet_allowed(pkt(0xFE, 0x83, 5, 1, 1, 9))  # SYNC_WRITE로 ID 쓰기
    assert not packet_allowed(pkt(1, 4, 42, 0, 0))  # REG_WRITE


def test_read_write_through_lerobot_bus(drv):
    bus = drv._robot.bus
    assert drv.locked_reason  # 서보와 맞는 보정이 없다
    assert bus.sync_read("Present_Position", normalize=False) == {m: 2048 for m in bus.motors}
    bus.sync_write("Goal_Position", {"shoulder_pan": 1000}, normalize=False)
    assert bytes(fake(drv).mem[bus.motors["shoulder_pan"].id][42:44]) == (1000).to_bytes(2, "little")
    assert bus.read("Present_Voltage", "gripper", normalize=False) == 0


def test_denied_write_raises_and_never_reaches_servo(drv):
    bus = drv._robot.bus
    n = len(fake(drv).sent)
    with pytest.raises(Exception, match="deny"):
        bus.write("ID", "gripper", 9, normalize=False)
    assert len(fake(drv).sent) == n


def test_silence_holds_position():
    t = [0.0]
    f = FakeBusTransport(now=lambda: t[0])
    hub = EspHub(f)
    hub.bus_open(1000000)
    f.mem[2][56:58] = (3000).to_bytes(2, "little")
    t[0] = 0.9
    hub.send(cmd="bus", op="hb")
    t[0] = 1.5  # hb 뒤 0.6초: 아직
    assert hub.readlines() == [] and f.open
    t[0] = 2.5  # 침묵 1.6초
    hub.pump()
    assert not f.open
    assert bytes(f.mem[2][42:44]) == (3000).to_bytes(2, "little")
    q = hub.bx(pkt(2, 2, 56, 2))
    with pytest.raises(BridgeError, match="closed"):
        hub.bx_replies(q)


def test_stale_reply_dropped_and_lines_split():
    f = FakeBusTransport()
    hub = EspHub(f)
    hub.bus_open(1000000)
    q1 = hub.bx(pkt(1, 2, 56, 2))
    f.push_line(json.dumps({"t": "a", "d": 100, "us": 5}))  # 초음파 줄이 끼어든다
    q2 = hub.bx(pkt(2, 2, 56, 2))
    assert hub.bx_replies(q2)[2] == 2  # q1의 늦은 응답은 버려지고 q2만
    assert q1 != q2
    assert [json.loads(x)["t"] for x in hub.readlines()] == ["a"]


def test_firmware_without_bus_is_reported():
    class Old(FakeBusTransport):
        def write(self, line):
            self.out.append(json.dumps({"t": "err", "msg": "unknown cmd"}))

    with pytest.raises(BridgeError, match="0.5"):
        EspHub(Old()).bus_open(1000000, timeout_s=0.5)


def test_usb_pull_raises(drv):
    fake(drv).dead = True
    with pytest.raises(OSError):
        drv._robot.bus.sync_read("Present_Position", normalize=False)


def test_ultrasonic_shares_the_port(drv):
    from so101_studio.perception.ultrasonic.link import open_transport

    tr = open_transport("fake")
    assert tr is drv._robot.bus.port_handler.hub  # 같은 포트를 다시 열지 않는다
    tr.close()


def test_doctor_probes_through_the_relay(monkeypatch):
    from so101_studio import doctor

    r = doctor.probe_servos("esp32:fake")
    assert r["state"] == "ok" and len(r["servos"]) == 6 and r["servos"][0]["model"] == 777 and not r["missing"]
    assert not esp_bridge._HUBS


def test_relay_waits_longer_than_direct_wiring_for_a_slow_reply(drv):
    """12-03 실물: 중계 왕복이 가끔 직결 기준 50ms를 넘어 읽기가 실패했다. 90ms 늦은 응답도 받는다."""
    fake(drv).reply_delay_s = 0.09
    bus = drv._robot.bus
    assert bus.sync_read("Present_Position", normalize=False) == {m: 2048 for m in bus.motors}
    assert bus.read("Present_Voltage", "gripper", normalize=False) == 0


def test_a_lost_read_reply_is_retried_twice_and_a_third_loss_still_fails(drv):
    """읽기는 두 번 더 시도한다(12-04 실물: 응답 유실 90/2000으로 1번 재시도가 모자랐다). 응답을 연속 2개 버려도 성공, 3개면 그대로 실패(그 뒤 0.5초 기준은 모터 컨트롤러 몫)."""
    bus = drv._robot.bus
    fake(drv).drop_replies = 1
    assert bus.sync_read("Present_Position", normalize=False)["gripper"] == 2048
    fake(drv).drop_replies = 2
    assert bus.sync_read("Present_Position", normalize=False)["gripper"] == 2048
    fake(drv).drop_replies = 3
    with pytest.raises(ConnectionError, match="no status packet"):
        bus.sync_read("Present_Position", normalize=False)
    assert bus.sync_read("Present_Position", normalize=False)  # 다음 읽기는 다시 된다


def test_a_flood_of_sensor_lines_does_not_slow_servo_reads(drv):
    """CHECK 중 손목 센서 a 줄이 쏟아져도 서보 읽기 20번이 0.5초 안에 끝난다(센서 줄은 JSON을 풀지 않고 초음파 쪽으로)."""
    import time

    f, bus = fake(drv), drv._robot.bus
    t0 = time.monotonic()
    for _ in range(20):
        for k in range(300):
            f.push_line(f'{{"t":"a","d":{k},"us":5}}')
        assert bus.sync_read("Present_Position", normalize=False)
    assert time.monotonic() - t0 < 0.5
    assert len(drv._robot.bus.port_handler.hub.readlines()) == 6000  # 센서 줄은 하나도 잃지 않았다


def test_hub_stats_record_round_trips_and_lost_replies(drv):
    bus, hub = drv._robot.bus, drv._robot.bus.port_handler.hub
    hub._rtt.clear()  # 연결 때의 빠른 읽기는 뺀다
    fake(drv).reply_delay_s = 0.02
    for _ in range(5):
        bus.read("Present_Voltage", "gripper", normalize=False)
    st = hub.stats()
    assert st["n"] == 5 and 15 <= st["p50"] <= 80 and st["max"] >= st["p50"] and st["lost"] == 0
    fake(drv).reply_delay_s = 0.0
    fake(drv).drop_replies = 1
    bus.read("Present_Voltage", "gripper", normalize=False)  # 한 번 잃고 재시도로 받음
    assert hub.stats()["lost"] == 1


def test_disconnect_logs_relay_stats(monkeypatch):
    got = []
    d = ArmDriver()
    d.event_sink = lambda kind, level, code, data: got.append((code, data))
    d.connect("esp32:fake", "esp-test")
    d._robot.bus.read("Present_Voltage", "gripper", normalize=False)
    d.disconnect()
    assert [c for c, _ in got].count("ARM-RELAY-STATS") == 1 and dict(got)["ARM-RELAY-STATS"]["n"] >= 1


def test_firmware_bus_lines_take_the_fast_path_split():
    """실제 펌웨어(esp32_scanner.ino)가 내는 bus·bx 줄 모양은 버스 큐로, 센서·기타 줄은 초음파 줄로 간다(접두어 판별이 펌웨어 형식에 묶여 있다)."""
    nl = chr(13) + chr(10)

    class Lines(FakeBusTransport):
        def __init__(self):
            super().__init__()
            self.pending = [x + nl for x in ('{"t":"bus","ok":true}', '{"t":"bus","err":"closed","q":7}', '{"t":"bx","q":3,"rx":"ffff01020000fb"}',
                                             '{"t":"a","d":120,"us":5}', '{"t":"hello","fw":"0.5"}')]

        def readlines(self):
            out, self.pending = self.pending, []
            return out

    hub = EspHub(Lines())
    hub.pump()
    assert [m.get("ok") or m.get("err") or m.get("rx") for m in hub._bus] == [True, "closed", "ffff01020000fb"]
    assert [json.loads(x)["t"] for x in hub.readlines()] == ["a", "hello"]


def test_read_health_is_six_bus_reads_not_one_per_servo(drv):
    """12-03 실물: 서보별 read 18번 + sync_read 3번이 중계에서 100~300ms라 Goal 쓰기가 멈췄다. 레지스터마다 sync_read 1번(6번)이다."""
    n = len(fake(drv).sent)
    h = drv.read_health()
    assert len(fake(drv).sent) - n == 6
    assert set(h["temperature_c"]) == set(drv._robot.bus.motors) and h["voltage_v"] == 0 and h["load_pct"]["gripper"] == 0
