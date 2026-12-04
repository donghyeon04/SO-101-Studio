"""그림자 후보: 45°로 놓인 물체는 앞면 메아리 없이 기준 메아리를 길어지게(또는 사라지게) 한다."""
import math

import pytest

from so101_studio.perception.ultrasonic import radar
from so101_studio.perception.ultrasonic.benchmark import build, do_check, make_source
from so101_studio.perception.ultrasonic.model import Box, load_config

_ = None
ANGLES = range(62, 119, 4)
# 12-04 실물 152035의 기준값과 스캔 62~118° (010 빈 판, 014 C 40×80을 45°로, 009 0° 물체)
BASE = [354.25, 327, 318.25, 315, 313.5, 304.5, 301.25, 299.25, 300.5, 299.75, 305.25, 307.25, 320.25, 346.5, 449.5]
UNSTABLE = {14, 18, 22, 50, 58, 62, 118, 130, 134}


def shadows(values, masked=(), arcs=(), raw=None):
    cfg = load_config()
    base = radar.Baseline(dict(zip(ANGLES, BASE)), UNSTABLE)
    vals = dict(zip(ANGLES, values))
    per = {a: ([] if v is None and a in masked else [v]) for a, v in vals.items()}
    return [(g["first"], g["last"]) for g in radar.find_shadows(per, vals, base, cfg, None, arcs, raw)]


EMPTY = [355, 327, 325, 322, 318, 315, _, _, _, _, 319, 315, 324, 346, 410]
TILTED = [592, 502, 562, 498, 562, 560, 559, _, _, _, 309, _, 414, 410, 548]
MASKED = {82, 86, 90, 94, 98, 102, 106, 110}


def test_real_empty_board_has_no_shadow():
    assert shadows(EMPTY, {86, 90, 94, 98}) == []


def test_real_tilted_object_gives_one_shadow():
    assert shadows(TILTED, MASKED) == [(66, 86)]


def test_vanished_echo_counts_but_masked_and_short_runs_do_not():
    gone = [355, _, _, _, 318, 315, 301, 299, 300, 300, 305, 307, 320, 346, 410]
    assert shadows(gone) == [(66, 74)]
    assert shadows(gone, {70}) == []  # 지워서 모르는 각도는 호를 끊는다
    assert shadows([355, _, _, 315, 318, 315, 301, 299, 300, 300, 305, 307, 320, 346, 410]) == [(66, 70)]  # 2개(shadow_min_arc 2, 12-04 demo 161431)
    assert shadows([355, _, 325, 315, 318, 315, 301, 299, 300, 300, 305, 307, 320, 346, 410]) == []  # 1개


def test_masked_angles_are_judged_by_raw_wheels():
    """팔 반사가 기준과 같은 거리(86~98°)라 지워진 각도: 지우기 전 값이 기준대로면 모름(빈 판), 길어지거나 사라졌으면 그림자."""
    base = dict(zip(ANGLES, BASE))
    assert shadows(EMPTY, {86, 90, 94, 98}, raw={a: [base[a] + 5] for a in (86, 90, 94, 98)}) == []
    assert shadows(TILTED, MASKED, raw={a: [562, None] for a in (90, 94, 98)}) == [(66, 98)]  # 중앙값 562
    assert shadows(TILTED, MASKED, raw={a: [None, None] for a in (90, 94, 98)}) == [(66, 98)]  # 사라짐
    assert shadows(TILTED, MASKED, raw={a: [base[a], None] for a in (90, 94, 98)}) == [(66, 86)]  # 바퀴 일부만 사라지면 기준 값이 이긴다


def test_shadow_next_to_dip_arc_is_dropped():
    assert shadows(TILTED, MASKED, arcs=[{"first": 90, "last": 94}]) == []


WALL = Box(150, 45, 0, width=10, length=260)  # 물체 자리 뒤의 반사체(실물의 약 300mm 기준 메아리)


def tilted_source(tmp_path, seed=3):
    cfg, clk, esp, arm = build([Box(150, 190, 45, width=40, length=80)], model=None, reach=None, seed=seed)
    src = make_source(cfg, clk, esp, arm, tmp_path)
    obj, esp.boxes = esp.boxes[0], [WALL]
    esp.max_incidence_deg, esp.occlude = 20.0, True
    src.calibrate()
    return src, esp, arm, obj


def test_sim_tilted_object_becomes_shadow_candidate_and_check_finds_it(tmp_path):
    src, esp, arm, box = tilted_source(tmp_path)
    esp.boxes = [WALL, box]
    assert src.scan().objects == []  # 앞면 메아리가 없다
    objs = src.rescan().objects
    assert len(objs) == 1 and objs[0].id in src.shadows, objs
    esp.max_incidence_deg = None  # 팔 센서는 위에서 본다
    res, probe, _t = do_check(src, arm, objs[0])
    assert res is not None, probe.info
    assert math.dist((res.x_mm, res.y_mm), (box.x, box.y)) < 15, (res, probe.info)


# 시뮬레이션 소음은 2개짜리 헛 그림자를 30씨앗 중 3개(1·17·26)에 낸다. 실물 기록 147개의 빈 판 스캔에는 0이다.
@pytest.mark.parametrize("seed", [2, 3, 4])
def test_sim_empty_board_has_no_shadow_candidate(tmp_path, seed):
    src, *_ = tilted_source(tmp_path, seed)
    assert src.rescan().objects == []


def test_shadow_through_ignore_zone_is_dropped(tmp_path):
    src, esp, _arm, box = tilted_source(tmp_path)
    esp.boxes = [WALL, box]
    obj = src.rescan().objects[0]
    x, y = radar.polar(src.cfg, src.shadows[obj.id]["center"], 280)  # 후보(175mm)는 구역 밖, 방향 선은 구역을 지난다
    src.ignore_zones = [(x, y, 30)]
    assert math.dist((obj.x_mm, obj.y_mm), (x, y)) > 30
    assert src.rescan().objects == []
