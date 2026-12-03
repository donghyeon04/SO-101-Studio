"""연결 고르기(결정 0083을 먼저 내는 방식, 0083 "이유" 마지막 줄): 대화창에서 고른 팔 연결을 local.yaml의 port에 쓰고 GUI를 다시 띄운다.
shortcut: 앱 안 교체(attach_real·detach_real)가 아니라 다시 시작이다. Backend.real을 생성자 밖에서 바꿀 수 있게 되면 그쪽으로 바꾼다."""
import os
import re
import subprocess
import sys
from pathlib import Path

from ..arm.esp_bridge import PREFIX

KINDS = {"sim": "시뮬레이션", "esp32": "실물 · ESP32 경유", "direct": "실물 · 직결"}
SIM_ONLY = {"--sim-engine": 1, "--sim-viewer": 0, "--sim-scenario": 1}  # 실물로 바꿀 때 뺄 옵션: 값 개수
_WAIT = ("import subprocess, sys, psutil\n"
         "try:\n    psutil.Process(int(sys.argv[1])).wait(60)\n"
         "except psutil.Error:\n    pass\n"
         "sys.exit(subprocess.call(sys.argv[2:]))\n")


def port_string(kind: str, device: str) -> str:
    return PREFIX + device if kind == "esp32" else device


def parse_port(port: str) -> tuple[str, str]:
    """local.yaml의 port -> (종류, 장치). 비었으면 ('direct', '')."""
    return ("esp32", port[len(PREFIX):]) if port.startswith(PREFIX) else ("direct", port)


def write_local_port(path: Path, port: str) -> None:
    """local.yaml의 port 줄만 바꾼다(주석·다른 키는 그대로). 없으면 덧붙인다."""
    text = path.read_text(encoding="utf-8") if path.exists() else "# 이 PC 전용(git 제외).\n"
    line = f"port: {port}"
    new, n = re.subn(r"(?m)^port:.*$", line, text)
    if not n:
        new = text + ("" if text.endswith("\n") else "\n") + line + "\n"
    path.write_text(new, encoding="utf-8")


def relaunch_argv(orig: list[str], sim: bool) -> list[str]:
    """지금 GUI를 띄운 명령줄(sys.orig_argv)에서 --sim만 바꾼 명령줄. 입구는 `-m so101_studio [옵션] gui` 또는 `-m so101_studio.gui [옵션]`."""
    out, skip = [], 0
    for a in orig:
        if skip:
            skip -= 1
            continue
        if a == "--sim":
            continue
        if not sim and a.split("=")[0] in SIM_ONLY:
            skip = 0 if "=" in a else SIM_ONLY[a]
            continue
        out.append(a)
    if sim:
        i = out.index("-m") + 2 if "-m" in out else len(out)
        out.insert(i if "gui" in out[i:] else len(out), "--sim")  # so101_studio는 --sim이 gui 앞(공통 옵션), so101_studio.gui는 어디든
    return out


def relaunch(argv: list[str]) -> None:
    """이 프로세스가 끝나기를 기다렸다가(포트가 풀린 뒤) argv를 새 콘솔 창에서 띄운다. 브라우저 탭은 새로 열지 않는다(지금 탭이 다시 붙는다)."""
    env = dict(os.environ, SO101_GUI_NO_BROWSER="1")
    flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
    subprocess.Popen([sys.executable, "-c", _WAIT, str(os.getpid()), *argv], env=env, cwd=os.getcwd(), creationflags=flags)
