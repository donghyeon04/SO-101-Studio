"""가상 ESP32의 팔 버스 쪽(결정 0082): 가짜 Feetech 서보 6개와 펌웨어와 같은 거름·침묵 감시. SerialTransport와 같은 write/readlines.
시험용이라 초음파는 없다(push_line으로 끼워 넣을 수 있다)."""
import json
import time

from .esp_bridge import expected_reply, packet_allowed

ADDR_GOAL, ADDR_PRESENT = 42, 56


class FakeBusTransport:
    def __init__(self, now=time.monotonic, silence_s: float = 1.0):
        self.now, self.silence_s = now, silence_s
        self.mem = {i: bytearray(256) for i in range(1, 7)}
        for m in self.mem.values():
            m[3], m[4] = 0x09, 0x03  # 모델 번호 777(STS3215)
            m[ADDR_PRESENT : ADDR_PRESENT + 2] = (2048).to_bytes(2, "little")
        self.open, self.last, self.out, self.sent = False, 0.0, [], []  # sent: 서보에 실제로 나간 패킷(시험용)
        self.dead = False
        self.reply_delay_s = 0.0  # 응답이 이만큼 늦게 나온다(중계 지연 시험)
        self.drop_replies = 0  # 앞으로 이 수만큼의 bx 응답을 버린다(응답 유실 시험)
        self._late: list[tuple[float, str]] = []

    def push_line(self, line: str) -> None:
        self.out.append(line)

    def _tick(self) -> None:
        if self.open and self.now() - self.last > self.silence_s:  # 침묵 감시: 현재 위치를 목표로
            for m in self.mem.values():
                m[ADDR_GOAL : ADDR_GOAL + 2] = m[ADDR_PRESENT : ADDR_PRESENT + 2]
            self.open = False
            self.out.append(json.dumps({"t": "bus", "err": "closed", "q": 0}))

    @staticmethod
    def _status(i: int, data: bytes) -> bytes:
        body = bytes([i, len(data) + 2, 0]) + data
        return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])

    def _serve(self, p: bytes) -> bytes:
        i, inst, a = p[2], p[4], p[5:-1]
        self.sent.append(p)
        if inst == 0x83:
            n = a[1]
            for k in range(2, len(a), n + 1):
                self.mem[a[k]][a[0] : a[0] + n] = a[k + 1 : k + 1 + n]
            return b""
        if inst == 0x82:
            return b"".join(self._status(d, bytes(self.mem[d][a[0] : a[0] + a[1]])) for d in a[2:])
        if i == 0xFE or i not in self.mem:
            return b""
        if inst == 2:
            return self._status(i, bytes(self.mem[i][a[0] : a[0] + a[1]]))
        if inst == 3:
            self.mem[i][a[0] : a[0] + len(a) - 1] = a[1:]
        return self._status(i, b"")

    def write(self, line: str) -> None:
        if self.dead:
            raise OSError("가짜 ESP32 USB 빠짐")
        self._tick()
        m = json.loads(line)
        if m.get("cmd") == "bus":
            op = m.get("op")
            if op == "open":
                self.open, self.last = True, self.now()
                self.out.append(json.dumps({"t": "bus", "ok": True}))
            elif op == "hb":
                self.last = self.now()
            elif op == "close":
                self.open = False
        elif m.get("cmd") == "bx":
            q, p = m["q"], bytes.fromhex(m["tx"])
            if not self.open:
                self.out.append(json.dumps({"t": "bus", "err": "closed", "q": q}))
            elif not packet_allowed(p):
                self.out.append(json.dumps({"t": "bus", "err": "deny", "q": q}))
            else:
                self.last = self.now()
                if expected_reply(p):
                    line = json.dumps({"t": "bx", "q": q, "rx": self._serve(p).hex()}, separators=(",", ":"))
                    if self.drop_replies > 0:
                        self.drop_replies -= 1
                    elif self.reply_delay_s:
                        self._late.append((self.now() + self.reply_delay_s, line))
                    else:
                        self.out.append(line)
                else:
                    self._serve(p)
        else:
            self.out.append(json.dumps({"t": "err", "msg": "unknown cmd"}))

    def readlines(self) -> list[str]:
        if self.dead:
            raise OSError("가짜 ESP32 USB 빠짐")
        self._tick()
        due = [ln for t, ln in self._late if t <= self.now()]
        self._late = [(t, ln) for t, ln in self._late if t > self.now()]
        out, self.out = self.out + due, []
        return out

    def close(self) -> None:
        pass
