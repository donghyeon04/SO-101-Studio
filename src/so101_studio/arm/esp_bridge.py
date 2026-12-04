"""팔 Feetech 버스를 ESP32가 UART로 중계한다 (결정 0082, ultrasonic-spec.md 7절 `bus`·`bx`).
EspHub: ESP32 USB 포트 하나를 팔과 초음파가 공유한다(줄을 갈라 준다). EspPortHandler: lerobot 버스의 scservo_sdk PortHandler 대신 쓴다."""
import functools
import json
import threading
import time
from collections import deque

from scservo_sdk import PortHandler

PREFIX = "esp32:"
FAKE = "fake"
HB_S = 0.2  # 하트비트 주기. ESP32는 1.0초 넘게 없으면 그 자리에 세우고 닫는다
RELAY_SLACK_MS = 70.0  # 직결 기준 패킷 대기(약 50ms)에 더하는 중계 왕복 여유(PC → USB → ESP32 → 서보 → USB). 실측 전 시작값: 12-03 실물에서 읽기가 1분에 한두 번 50ms를 넘었다. 분포는 hub.stats()·ARM-RELAY-STATS 기록으로 잰다
READ_RETRIES = 2  # 읽기(되풀이해도 안전)를 두 번 더 시도한다(총 3번). 쓰기는 안 한다. 12-04 실물 집는 동작 중 COMM-LOST 4번(runs/20261204-170357·170710·170759·171213): 응답 유실 90/2000, p99 78ms, max 125ms인데 1번 재시도로는 모자랐다. 비용: 진짜 끊김 감지 약 0.5 → 0.7초, comm_s 0.5와 ESP32 1.0초 침묵 정지는 그대로


class BridgeError(RuntimeError):
    pass


def packet_allowed(p: bytes) -> bool:
    """펌웨어 busAllowed와 같은 규칙(가상 ESP32가 쓴다): FF FF, ID 1~6·방송, PING·READ·WRITE·SYNC_READ·SYNC_WRITE만, ID(5)·baud(6) 쓰기 거부."""
    if len(p) < 6 or p[:2] != b"\xff\xff" or p[3] + 4 != len(p):
        return False
    pid, inst, a = p[2], p[4], p[5:-1]
    if not (1 <= pid <= 6 or pid == 0xFE):
        return False
    if inst == 1:
        return True
    if inst == 2:
        return len(a) == 2
    if inst == 3:
        return len(a) >= 2 and not (a[0] <= 6 and a[0] + len(a) - 1 > 5)
    if inst == 0x82:
        return len(a) >= 3 and all(1 <= i <= 6 for i in a[2:])
    if inst == 0x83:
        if len(a) < 2 or a[1] < 1 or (len(a) - 2) % (a[1] + 1):
            return False
        return all(1 <= a[i] <= 6 for i in range(2, len(a), a[1] + 1)) and not (a[0] <= 6 and a[0] + a[1] > 5)
    return False


def expected_reply(p: bytes) -> int:
    """이 요청에 서보가 보낼 응답 바이트 수(0 = 응답 없음). 펌웨어 busExpect와 같다."""
    if p[2] == 0xFE and p[4] != 0x82:
        return 0
    return {1: 6, 3: 6, 2: 6 + p[6] if len(p) > 6 else 0, 0x82: (p[3] - 4) * (6 + p[6]) if len(p) > 6 else 0}.get(p[4], 0)


class EspHub:
    """transport(write(line), readlines()): SerialTransport 또는 가상 ESP32. 읽기는 부르는 쪽 스레드가 pump로 한다(스레드는 하트비트뿐)."""

    def __init__(self, transport, name: str = ""):
        self.tx, self.name, self.refs = transport, name, 0
        self._lock = threading.RLock()
        self._lines: deque[str] = deque()  # 초음파 쪽(Link)이 가져갈 줄
        self._bus: deque[dict] = deque()
        self._q = 0
        self._open = False
        self._hb: threading.Thread | None = None
        self._rtt: deque[float] = deque(maxlen=2000)  # 응답이 온 bx 왕복(ms)
        self.lost = 0  # 응답이 끝내 안 온 bx 수(다음 bx를 보낼 때 센다)

    def pump(self) -> None:
        with self._lock:
            for line in self.tx.readlines():
                # 펌웨어는 bus·bx 줄을 {"t":"bus"…}·{"t":"bx"…}로 시작해 보낸다(esp32_scanner.ino busErr·handleBus). 그 앞 형식이 바뀌면 여기와 test_firmware_bus_lines_take_the_fast_path_split를 같이 고친다
                if not line[:12].replace(" ", "").startswith('{"t":"b'):  # 센서 측정 줄(a·r·done)은 JSON을 풀지 않고 바로 초음파 쪽으로(CHECK 중 줄이 쏟아져도 서보 읽기가 안 늦게)
                    self._lines.append(line)
                    continue
                try:
                    m = json.loads(line)
                except json.JSONDecodeError:
                    m = None
                if isinstance(m, dict) and m.get("t") in ("bx", "bus"):
                    self._bus.append(m)
                else:
                    self._lines.append(line)

    def send(self, **msg) -> None:
        with self._lock:
            self.tx.write(json.dumps(msg, separators=(",", ":")))

    # --- 초음파(Link) 쪽 transport 모양 ---
    def write(self, line: str) -> None:
        with self._lock:
            self.tx.write(line)

    def readlines(self) -> list[str]:
        with self._lock:
            self.pump()
            out = list(self._lines)
            self._lines.clear()
            return out

    def close(self) -> None:  # 초음파 쪽이 닫아도 팔이 쓰는 동안은 포트를 닫지 않는다
        release(self)

    # --- 버스 쪽 ---
    def bus_open(self, baud: int, timeout_s: float = 4.0) -> None:
        """포트를 열면 ESP32가 리셋될 수 있어(부팅 약 1초) 첫 명령이 사라진다. 0.5초마다 다시 보내며 기다린다."""
        end, resend = time.monotonic() + timeout_s, 0.0
        while time.monotonic() < end:
            with self._lock:
                if time.monotonic() >= resend:
                    self._bus.clear()
                    self.send(cmd="bus", op="open", baud=baud)
                    resend = time.monotonic() + 0.5
                self.pump()
                while self._bus:
                    if self._bus.popleft().get("ok"):
                        self._start_hb()
                        return
                if any("unknown cmd" in ln for ln in self._lines):
                    raise BridgeError("ESP32 펌웨어 0.5 이상이 필요하다(bus 명령을 모른다)")
            time.sleep(0.002)
        raise BridgeError("ESP32가 bus open에 응답하지 않는다")

    def _start_hb(self) -> None:
        self._open = True
        if self._hb is None or not self._hb.is_alive():
            self._hb = threading.Thread(target=self._beat, daemon=True)
            self._hb.start()

    def _beat(self) -> None:
        while self._open:
            time.sleep(HB_S)
            try:
                if self._open:
                    self.send(cmd="bus", op="hb")
            except Exception:  # noqa: BLE001  포트가 사라졌다: 쓰기 쪽이 예외를 내므로 여기서는 끝낸다
                return

    def bus_close(self) -> None:
        self._open = False
        try:
            self.send(cmd="bus", op="close")
        except Exception:  # noqa: BLE001, S110 USB가 이미 빠졌다
            pass

    def bx(self, packet: bytes) -> int:
        with self._lock:
            self._q += 1
            self.send(cmd="bx", q=self._q, tx=packet.hex())
            return self._q

    def stats(self) -> dict:
        """bx 왕복 분포(ms)와 응답 없던 수: {n, mean, p50, p99, max, lost}. 중계 패킷 대기 시간을 정하는 근거."""
        with self._lock:  # 다른 스레드가 덧붙이는 중에 정렬하면 RuntimeError라 복사부터
            r, lost = sorted(self._rtt), self.lost
        if not r:
            return {"n": 0, "mean": None, "p50": None, "p99": None, "max": None, "lost": lost}
        pick = lambda f: round(r[min(len(r) - 1, int(f * len(r)))], 1)
        return {"n": len(r), "mean": round(sum(r) / len(r), 1), "p50": pick(0.5), "p99": pick(0.99), "max": round(r[-1], 1), "lost": lost}

    def bx_replies(self, q: int) -> bytes:
        """지금까지 온 q번 응답 바이트(없으면 빈 값). 거부·닫힘이면 BridgeError."""
        out = b""
        with self._lock:
            self.pump()
            while self._bus:
                m = self._bus.popleft()
                if m.get("q") != q:
                    continue  # 포기한 요청의 늦은 응답
                if m.get("err"):
                    raise BridgeError(f"ESP32 버스 {m['err']}" + (" (침묵 감시로 멈춤: 다시 연결해야 한다)" if m["err"] == "closed" else ""))
                out += bytes.fromhex(m.get("rx", ""))
        return out


_HUBS: dict[str, EspHub] = {}
_REG_LOCK = threading.Lock()


def acquire(port: str) -> EspHub:
    """같은 포트는 한 번만 연다. port는 COM 이름 또는 'fake'(가짜 서보가 든 가상 ESP32)."""
    with _REG_LOCK:
        hub = _HUBS.get(port)
        if hub is None:
            if port == FAKE:
                from .fake_bus import FakeBusTransport

                tr = FakeBusTransport()
            else:
                from ..perception.ultrasonic.link import SerialTransport

                tr = SerialTransport(port, 921600)
            hub = _HUBS[port] = EspHub(tr, port)
        hub.refs += 1
        return hub


def release(hub: EspHub) -> None:
    with _REG_LOCK:
        hub.refs -= 1
        if hub.refs <= 0:
            hub._open = False
            _HUBS.pop(hub.name, None)
            if hasattr(hub.tx, "close"):
                hub.tx.close()


def shared(port: str) -> EspHub | None:
    """팔이 이미 연 ESP32 포트면 그 허브(초음파가 같은 포트를 열 때)."""
    with _REG_LOCK:
        hub = _HUBS.get(port)
        if hub:
            hub.refs += 1
        return hub


class EspPortHandler(PortHandler):
    def __init__(self, port_name: str):
        super().__init__(port_name)
        self.hub: EspHub | None = None
        self._rx = bytearray()
        self._q = 0
        self._t0: float | None = None  # 응답을 기다리는 bx를 보낸 시각(응답이 처음 오면 왕복을 기록한다)

    def setPacketTimeout(self, packet_length):
        self.packet_start_time = self.getCurrentTime()
        self.packet_timeout = self.tx_time_per_byte * (packet_length + 3.0) + 50 + RELAY_SLACK_MS

    def openPort(self):
        self.hub = acquire(self.port_name)
        try:
            self.hub.bus_open(self.baudrate)
        except BaseException:
            release(self.hub)
            self.hub = None
            raise
        self.is_open = True
        self.tx_time_per_byte = 1000.0 / self.baudrate * 10.0
        return True

    def setBaudRate(self, baudrate):
        self.baudrate = baudrate
        if self.is_open:
            self.hub.bus_open(baudrate)
            self.tx_time_per_byte = 1000.0 / baudrate * 10.0
            return True
        return self.openPort()

    def closePort(self):
        if self.hub:
            self.hub.bus_close()
            release(self.hub)
            self.hub = None
        self.is_open = False

    def clearPort(self):
        self._rx.clear()

    def _fill(self) -> None:
        got = self.hub.bx_replies(self._q)
        if got and self._t0 is not None:
            self.hub._rtt.append((time.monotonic() - self._t0) * 1000)
            self._t0 = None
        self._rx += got

    def getBytesAvailable(self):
        self._fill()
        return len(self._rx)

    def readPort(self, length):
        self._fill()
        if not self._rx:
            time.sleep(0.0002)  # SDK가 바쁘게 도는 것을 완화
        out = bytes(self._rx[:length])
        del self._rx[:length]
        return out

    def writePort(self, packet):
        self._rx.clear()
        if self._t0 is not None:  # 앞 요청의 응답이 끝내 안 왔다
            self.hub.lost += 1
        self._q = self.hub.bx(bytes(packet))
        self._t0 = time.monotonic() if expected_reply(bytes(packet)) else None
        return len(packet)


def attach(bus, port: str) -> None:
    """lerobot FeetechMotorsBus의 포트 핸들러(와 동기 읽기·쓰기가 쥔 참조)를 ESP32 중계로 바꾼다. bus.connect() 전에 부른다."""
    h = EspPortHandler(port)
    bus.port_handler = bus.sync_reader.port = bus.sync_writer.port = h
    for name in ("read", "sync_read"):  # 읽기는 한 번 더 시도한다(호출이 num_retry를 따로 주면 그대로)
        bus.__dict__[name] = functools.partial(_with_retry, getattr(bus, name))


def _with_retry(read, *a, num_retry=READ_RETRIES, **k):
    return read(*a, num_retry=num_retry, **k)


class EspSerial:
    """doctor의 읽기 전용 탐침이 쓰는 pyserial 모양(reset_input_buffer·write·flush·read·close). 중계로 PING·READ를 보낸다."""

    def __init__(self, port: str):
        self._h = EspPortHandler(port)
        self._h.openPort()

    def reset_input_buffer(self) -> None:
        self._h.clearPort()

    def write(self, data: bytes) -> int:
        return self._h.writePort(data)

    def flush(self) -> None:
        pass

    def read(self, n: int, timeout_s: float = 0.05) -> bytes:
        out, end = b"", time.monotonic() + timeout_s
        while len(out) < n and time.monotonic() < end:
            out += self._h.readPort(n - len(out))
        return out

    def close(self) -> None:
        self._h.closePort()
