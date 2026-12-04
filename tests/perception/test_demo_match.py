"""시연 목록 맞추기(11.3.6, 결정 0090): 가짜 CHECK 값으로 모든 갈래."""
import math

import pytest

from so101_studio.core.types import DetectedObject
from so101_studio.perception.ultrasonic.demo_match import _chord, match_demo

OBJS = [{"id": "A", "width_mm": 30, "length_mm": 100},
        {"id": "B", "width_mm": 50, "length_mm": 50},
        {"id": "C", "width_mm": 40, "length_mm": 80}]


def check(c3, c4, phi):
    return DetectedObject("cand", 200, 100, phi, width_mm=c4, length_mm=c3, confidence=0.9, source="ultrasonic")


def made(obj, theta, phi, d3=0.0, d4=0.0):
    """물체를 theta로 둔 CHECK 값(오차 d3, d4)."""
    o = next(o for o in OBJS if o["id"] == obj)
    base = phi or 0.0
    return check(_chord(o["width_mm"], o["length_mm"], base - theta) + d3,
                 _chord(o["width_mm"], o["length_mm"], base + 90 - theta) + d4, phi)


@pytest.mark.parametrize("obj,theta", [("A", 30), ("B", 0), ("C", 120)])
def test_normal(obj, theta):
    got = match_demo(made(obj, theta, float(theta)), OBJS, set())
    assert got == (obj, pytest.approx(theta))


@pytest.mark.parametrize("obj", ["A", "B", "C"])
@pytest.mark.parametrize("d4", [4, -4])
def test_width_error(obj, d4):
    got = match_demo(made(obj, 90, 90.0, 0, d4), OBJS, set())
    assert got[0] == obj


def test_pm4_wrong_object_is_flagged():
    """±4(한 현 또는 두 현)에서 틀린 물체로 맞으면 늘 US-MATCH-AMBIG, 건너뛰지는 않는다."""
    errs = [(a, b) for a in (-4, 0, 4) for b in (-4, 0, 4) if (a, b) != (0, 0)]
    bad = []
    for o in OBJS:
        for t in range(0, 180, 5):
            for phi in (float(t), t + 2.5):
                for d3, d4 in errs:
                    info = {}
                    got = match_demo(made(o["id"], t, phi, d3, d4), OBJS, set(), info=info)
                    if got is None or (got[0] != o["id"] and info["event"] != "US-MATCH-AMBIG"):
                        bad.append((o["id"], t, phi, d3, d4, got))
    assert not bad, f"{len(bad)}건: {bad[:10]}"


def test_width_error_moves_rectangle_angle():
    """알려진 한계: 폭이 길게 재지면 현이 기운 자세로 설명돼 A·C의 각도가 φ에서 벗어난다."""
    assert match_demo(made("C", 90, 90.0, 0, 4), OBJS, set()) == ("C", 60.0)


@pytest.mark.parametrize("obj,sign,d,want", [("A", 1, 5, "A"), ("A", 1, 8, "A"), ("C", -1, 5, "C"), ("C", -1, 8, "A")])
def test_off_toward_neighbor(obj, sign, d, want):
    """폭이 이웃 폭 쪽으로 5~8 어긋남: A(100)·C(80)는 길이로 갈린다. C가 8 좁게 재지면 A가 되고 모호 표시가 붙는다."""
    info = {}
    got = match_demo(made(obj, 90, 90.0, 0, sign * d), OBJS, set(), info=info)
    assert got[0] == want and (want == obj or info["event"] == "US-MATCH-AMBIG")


@pytest.mark.parametrize("c3,c4,phi,want", [(75.6, 68.7, 20.5, {"A": 39.0, "B": 6.9, "C": 25.1}),  # A는 30×100 값
                                            (65.0, 83.4, None, {"A": 37.4, "B": 18.4, "C": 22.2})])
def test_real_1204_errors(c3, c4, phi, want):
    info = {}
    got = match_demo(check(c3, c4, phi), OBJS, set(), info=info)
    assert info["errors"] == pytest.approx(want, abs=0.2)
    if want["B"] < 12:  # 001: B, 손은 두 해의 한가운데(φ + 45°)
        assert got == ("B", pytest.approx(65.5))
    else:  # 003: 이물
        assert got is None and info["reason"] == "foreign" and info["event"] == "US-MATCH-SKIP"
        assert (info["c3"], info["c4"], info["phi"]) == (65.0, 83.4, None)


def test_already_moved():
    info = {}
    assert match_demo(check(75.6, 68.7, 20.5), OBJS, {"B"}, info=info) is None
    assert info["reason"] == "already_moved" and info["event"] == "US-MATCH-SKIP"


def test_ambiguous_takes_smaller_error():
    info = {}
    got = match_demo(check(85, 35, 0.0), OBJS, set(), info=info)  # A e=5.8, C e=7.7
    assert got[0] == "A" and info["event"] == "US-MATCH-AMBIG" and info["confidence_delta"] == -0.2
    assert match_demo(check(85, 35, 0.0), OBJS, {"A"})[0] == "C"


def test_square_angle():
    assert match_demo(made("B", 20, 30.0), OBJS, set()) == ("B", pytest.approx(30.0))  # 어긋남 10° → φ
    assert match_demo(made("B", 0, 40.0), OBJS, set()) == ("B", pytest.approx(85.0))  # 어긋남 40° → φ + 45 (mod 90)
    assert match_demo(made("B", 0, 80.0), OBJS, set()) == ("B", pytest.approx(80.0))  # 80°는 90° 주기로 10° → φ


@pytest.mark.parametrize("obj,theta,want", [("C", 90, 90), ("C", 0, 0), ("A", 110, 90), ("A", 15, 0)])
def test_weak_phi_rectangle_takes_longer_chord_axis(obj, theta, want):
    assert match_demo(made(obj, theta, None), OBJS, set()) == (obj, want)


def test_real_1204_weak_phi():
    """12-04 실물 121932 us-2(C 40×80): φ 없음, 90° 선이 길다 → 긴 축 90°. e 17.3이라 foreign이고 실행기가 C 하나·허용 오차 무한으로 다시 맞춘다."""
    res = check(55.1, 94.5, None)
    assert match_demo(res, OBJS, set()) is None
    assert match_demo(res, [o for o in OBJS if o["id"] == "C"], set(), chord_tol_mm=math.inf) == ("C", 90.0)


@pytest.mark.parametrize("c3,c4,phi,angle", [
    (36.1, 0, None, 90), (35, 0.97, 20.0, 110), (35, 0, 120.0, 30),  # L3만: 긴 축 = φ + 90°
    (0, 35, None, 0), (14.9, 35, 20.0, 20),                          # L4만: 긴 축 = φ
    (35, 0, 90.0, 0), (67, 0, None, 90), (68, 0, None, None), (0, 80, 20.0, None)])  # A의 중간값 67.2 너머는 모름
def test_one_chord(c3, c4, phi, angle):
    assert match_demo(check(c3, c4, phi), OBJS, {"B", "C"}) == ("A", angle)  # B·C를 옮긴 뒤라 A만


def test_one_chord_square_angle_unknown():
    assert match_demo(check(60, 0, 20.0), OBJS, {"A", "C"}) == ("B", None)


@pytest.mark.parametrize("c3,c4,used", [(60, 0, set()), (20, 0, set()), (0, 0, set()), (35, 0, {"A"}),
                                        (43.9, 0.97, set())])  # 마지막: 12-04 실물 004, A·C 둘 다 범위 안
def test_one_chord_skip(c3, c4, used):
    info = {}
    assert match_demo(check(c3, c4, None), OBJS, used, info=info) is None
    assert info["reason"] == "one_chord"


def test_config_thresholds():
    assert match_demo(check(75.6, 68.7, 20.5), OBJS, set(), chord_tol_mm=5) is None
    assert math.isclose(_chord(30, 80, 0), 80) and math.isclose(_chord(30, 80, 90), 30)
