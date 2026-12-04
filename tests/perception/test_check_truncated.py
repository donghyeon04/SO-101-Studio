"""CHECK 선의 메아리가 지나간 끝에 닿으면 길이는 하한이고, 조금 가다 만 조각은 쓰지 않는다 (12-04 실물 20261204-112258 us-3)."""
import math

import pytest

from so101_studio.perception.ultrasonic.check import Probe, ring_offset, unmeasured_axes
from so101_studio.perception.ultrasonic.model import load_config


def analyze(lo, hi, hit_from, hit_to):
    """x축 선을 lo~hi만 지났고 hit_from~hit_to에서 높이 30 메아리."""
    p = Probe.__new__(Probe)
    p.cfg = load_config(line_mm=140)
    pts = [(x, 0.0, 140.0, 110.0 if hit_from <= x <= hit_to else 140.0) for x in range(lo, hi + 1, 2)]
    return p._analyze(pts, (0.0, 0.0), (1.0, 0.0), [])[0]


@pytest.mark.parametrize("args,ends", [((0, 140, 40, 100), []), ((13, 128, 60, 128), ["end"]),
                                       ((0, 140, 0, 60), ["start"]), ((10, 120, 0, 140), ["start", "end"])])
def test_truncated_ends(args, ends):
    assert analyze(*args)["truncated"] == ends


def test_tiny_fragment_gives_no_hit():
    assert analyze(132, 140, 132, 140) is None


@pytest.mark.parametrize("dirs,want", [([], ["x", "y"]), ([(1, 0), (1, 0)], ["y"]),  # 12-04 124859: L1·L3(x)만
                                       ([(0, -1)], ["x"]), ([(1, 0), (0, 1)], []), ([(0.707, 0.707), (-0.707, 0.707)], [])])
def test_unmeasured_axes(dirs, want):
    assert unmeasured_axes(dirs) == want


def test_ring_offset():
    arc = [math.radians(a) for a in range(40, 141, 10)]  # +y 쪽 호 하나(12-04 131216)
    side, (x, y) = ring_offset(arc, 60)
    assert side > 0.7 and x == pytest.approx(0, abs=1e-9) and y > 40
    both = arc + [a + math.pi for a in arc]  # 긴 물체: 마주 보는 두 호
    assert ring_offset(both, 60)[0] < 0.01 and ring_offset([], 60) == (0.0, (0.0, 0.0))
