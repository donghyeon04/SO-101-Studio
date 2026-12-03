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
