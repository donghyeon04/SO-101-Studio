"""작업대 좌표 격자 도안(결정 0076): 인쇄용 판(tools/table_mat.py)과 GUI 바닥(3D 장면)이 같은 그림을 쓴다.
위에서 내려다본 그림이다(작업대 x 오른쪽, y 위쪽, 결정 0013)."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG, MINOR, MAJOR, INK, SOFT = "#eceef1", "#cdd2d8", "#8f97a1", "#1f2937", "#5b6472"
FONT = Path("C:/Windows/Fonts/malgun.ttf")


def draw(W: float, H: float, dpi: int) -> Image.Image:
    s = dpi / 25.4
    img = Image.new("RGB", (round(W * s), round(H * s)), BG)
    d = ImageDraw.Draw(img)

    def P(x, y):  # 작업대 mm → 픽셀(y가 위쪽)
        return (x * s, (H - y) * s)

    def lw(mm):
        return max(1, round(mm * s))

    def text(x, y, t, mm, fill=SOFT, anchor="mm"):
        f = ImageFont.truetype(str(FONT), round(mm * s)) if FONT.exists() else ImageFont.load_default()
        d.text(P(x, y), t, fill=fill, font=f, anchor=anchor)

    for v in range(0, int(W) + 1, 10):
        d.line([P(v, 0), P(v, H)], fill=MAJOR if v % 50 == 0 else MINOR, width=lw(0.45 if v % 50 == 0 else 0.2))
    for v in range(0, int(H) + 1, 10):
        d.line([P(0, v), P(W, v)], fill=MAJOR if v % 50 == 0 else MINOR, width=lw(0.45 if v % 50 == 0 else 0.2))
    for v in range(50, int(W), 50):  # 아래·위 테두리에 x
        text(v, 4, str(v), 3.0)
        text(v, H - 4, str(v), 3.0)
    for v in range(50, int(H), 50):  # 왼쪽·오른쪽 테두리에 y
        text(5, v, str(v), 3.0)
        text(W - 5, v, str(v), 3.0)
    d.line([P(0, 0), P(30, 0)], fill=INK, width=lw(1.0))
    d.line([P(0, 0), P(0, 30)], fill=INK, width=lw(1.0))
    text(34, 4, "x", 3.6, INK)
    text(5, 35, "y", 3.6, INK)
    text(8, 8, "(0,0)", 2.8, INK, "lm")
    bx, by = W - 112, 14  # 100mm 막대: 오른쪽 아래 구석
    d.rectangle([P(bx, by + 1), P(bx + 100, by - 1)], fill=INK)
    text(bx + 50, by + 5, "100 mm (인쇄 배율 확인)", 2.4, SOFT)
    return img
