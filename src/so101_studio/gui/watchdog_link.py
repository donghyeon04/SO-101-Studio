"""감시 프로세스 연결 (decisions/0026): 함께 띄우기, 서버 heartbeat, 등록, 상태 읽기."""

import asyncio
import os
import subprocess
import sys
import time

import httpx

PORT = 8090
STOP_PORT = 8091
HB_S = 0.2
STATUS_EVERY = 5  # heartbeat 5번에 한 번(1초) 상태를 읽는다
TIMEOUT_S = 0.15
LAG_S = 0.6  # 서버 heartbeat 성공 사이가 이보다 길면 on_lag로 남긴다(감시는 1.0초에 작동)
TICK_STALE_S = 1.5  # 감시 루프가 이만큼 돌지 않았으면 죽은 것으로 본다(필드는 REQ-043부터, 없으면 응답만으로 판정)

def browser_hb_js(port: int = PORT) -> str:
    """브라우저 heartbeat 스크립트. 감시 프로세스 포트를 따른다(시험용 서버가 다른 감시 프로세스에 heartbeat를 보내지 않게)."""
    return f"""
<script>
// Worker를 쓴다. 숨겨진 탭의 setInterval은 브라우저가 1초 이상으로 늦춰 감시가 끊김으로 본다
window.so101Hb = (on) => {{
  if (on && !window.so101HbWorker) {{
    const url = `http://${{location.hostname}}:{port}/hb?src=browser`;
    const code = `setInterval(() => fetch(${{JSON.stringify(url)}}).catch(() => {{}}), {int(HB_S * 1000)})`;
    window.so101HbWorker = new Worker(URL.createObjectURL(new Blob([code])));
  }} else if (!on && window.so101HbWorker) {{
    window.so101HbWorker.terminate();
    window.so101HbWorker = null;
  }}
}};
</script>
"""


BROWSER_HB_JS = browser_hb_js()


class WatchdogLink:
    def __init__(self, sim: bool = True, port: int = PORT, stop_port: int = STOP_PORT):
        self.sim, self.port, self.stop_port = sim, port, stop_port
        self.status: dict | None = None
        self.want_armed = False  # 조작할 브라우저가 생겨야 켠다. 그 전에는 브라우저 heartbeat가 없어 끊김으로 보인다
        self.run_dir: str | None = None  # 감시 기록을 남길 실행 폴더. 다시 연결하면 폴더가 새로 생긴다
        self._armed = False
        self._proc: subprocess.Popen | None = None
        self.on_lag = None  # on_lag(dict): 서버 heartbeat가 LAG_S 넘게 못 간 일을 실행 기록에 남긴다(12-04 실물 WATCHDOG-TRIP 원인 찾기)

    def start(self, run_dir: str | None = None) -> None:
        """감시 프로세스를 띄운다. 이미 떠 있어도 기록은 등록할 때 이번 실행 폴더로 옮긴다. 이미 떠 있으면 그것을 쓴다. Windows에서는 같은 포트에 두 번 열려 요청이 아무 쪽으로나 간다."""
        self.run_dir = run_dir
        try:
            httpx.get(f"http://127.0.0.1:{self.port}/status", timeout=TIMEOUT_S).raise_for_status()
            return
        except httpx.HTTPError:
            pass
        cmd = [sys.executable, "-m", "so101_studio.watchdog", "--port", str(self.port)] + (["--sim"] if self.sim else [])
        if run_dir:  # 기록을 실행 폴더에 남겨 한 시간축으로 합친다 (decisions/0030)
            cmd += ["--run-dir", run_dir]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL)

    def stop(self) -> None:
        if self._proc:
            self._proc.terminate()

    def text(self) -> str:
        if not self.alive:
            return "꺼짐"
        return "작동함" if self.status.get("tripped") else "정상"

    @property
    def alive(self) -> bool:
        """감시가 응답하는가. 아니면 실제 팔 명령을 막는다.
        GUI가 강제로 꺼지면 감시 프로세스가 남는다. 남은 것이 --sim이면 기록만 하므로 실제 팔에서는 없는 것으로 친다."""
        if self.status is None or self.status.get("sim", self.sim) != self.sim:
            return False
        age = self.status.get("last_tick_age_s")  # 감시 스레드가 죽으면 HTTP는 답해도 이 값이 커진다 (REQ-043)
        return age is None or age <= TICK_STALE_S

    def rearm(self) -> None:
        """정지 해제 뒤 부른다. 감시 프로세스의 작동 상태는 다시 등록해야 풀린다."""
        self._armed = False

    async def run(self) -> None:
        """이벤트 루프에서 돈다. 루프가 멈추면 heartbeat도 멈추고, 그것을 감시 프로세스가 본다."""
        base = f"http://127.0.0.1:{self.port}"
        n, last_ok, fails, loop_t = 0, None, 0, time.monotonic()
        async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
            while True:
                now = time.monotonic()
                loop_gap, loop_t = now - loop_t, now  # 이벤트 루프가 sleep 뒤 늦게 돌아왔는가
                try:
                    await client.get(f"{base}/hb", params={"src": "server"})
                    done = time.monotonic()
                    if last_ok is not None and done - last_ok > LAG_S and self.on_lag:  # 루프 멈춤인지(loop_gap) heartbeat 실패 연속인지(fails) 가른다
                        self.on_lag({"since_last_hb_s": round(done - last_ok, 3), "loop_gap_s": round(loop_gap, 3), "failed_hb": fails})
                    last_ok, fails = done, 0
                    if self.want_armed and not self._armed:
                        body = {"armed": True, "pid": os.getpid(), "stop_port": self.stop_port}
                        if self.run_dir:  # 받아 주지 않으면(400) 감시 꺼짐으로 보고 실제 팔을 막는다
                            body["run_dir"] = os.path.abspath(self.run_dir)
                        (await client.post(f"{base}/arm", json=body)).raise_for_status()
                        self._armed = True
                    if n % STATUS_EVERY == 0:
                        self.status = (await client.get(f"{base}/status")).json()
                except (httpx.HTTPError, ValueError):
                    self.status, self._armed = None, False  # 다시 살아나면 등록부터 다시 한다
                    fails += 1
                n += 1
                await asyncio.sleep(HB_S)
