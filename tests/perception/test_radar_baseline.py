"""기준값을 방향별로 만든다(ultrasonic-spec 5절 1·2·7, 2026-12-02 R1: 서보 지연이 정·역 값을 가파른 각도에서 어긋나게 해 106~118°가 불안정으로 빠졌다)."""
from so101_studio.perception.ultrasonic import radar
from so101_studio.perception.ultrasonic.model import load_config

ANGLES = range(10, 171, 4)
SLOPE = (106, 110, 114)  # 정방향 값이 40mm 작게 나오는 가파른 각도


def _pass(direction, value):
    return radar.Pass(direction, [(0, a, value(a, direction)) for a in ANGLES])


def _empty(a, direction):
    return 400.0 - (40.0 if direction > 0 and a in SLOPE else 0.0)


def test_direction_only_offset_is_not_unstable_and_object_arc_is_found():
    base = radar.make_baseline([_pass(d, _empty) for d in (1, -1, 1, -1)])
    assert not base.unstable  # (가) 방향별 어긋남만 있는 각도는 안 빠진다
    assert base.fwd[110] == 360.0 and base.rev[110] == 400.0 and base.d[110] == 380.0

    cfg = load_config()
    # 물체가 106~114°를 기준값보다 100mm 가깝게 가린다(바퀴 방향별 기준값 기준)
    obj = lambda a, direction: _empty(a, direction) - (100.0 if a in SLOPE else 0.0)
    passes = [_pass(1, obj), _pass(-1, obj)]
    vals, _ = radar.combine(passes, None, cfg, base)
    cands, arcs = radar.find_candidates(vals, base, cfg)
    assert len(arcs) == 1 and (arcs[0]["first"], arcs[0]["last"]) == (106, 114)  # (나) 호가 잡힌다
    assert len(cands) == 1


def test_same_direction_disagreement_is_still_unstable():
    flaky = lambda a, direction: 400.0 + (30.0 if a == 90 and direction > 0 else 0.0)
    a_pass = lambda direction, k: radar.Pass(direction, [(0, a, flaky(a, direction) + (k if a == 90 else 0)) for a in ANGLES])
    base = radar.make_baseline([a_pass(1, 0), a_pass(-1, 0), a_pass(1, 25), a_pass(-1, 0)])  # 정방향 두 바퀴가 25mm 차이
    assert base.unstable == {90}


def test_old_baseline_without_directions_is_unchanged(tmp_path):
    old = radar.Baseline({a: 400.0 for a in ANGLES}, set())
    assert old.offset(1, 110) == 0.0
    passes = [_pass(1, _empty), _pass(-1, _empty)]
    vals, _ = radar.combine(passes, None, load_config(), old)
    assert vals[110] == 380.0  # 옛 방식: 방향을 섞어 중앙값
    old.save(tmp_path / "b.json")
    assert radar.Baseline.load(tmp_path / "b.json").fwd is None


def test_baseline_roundtrip_keeps_directions(tmp_path):
    base = radar.make_baseline([_pass(d, _empty) for d in (1, -1, 1, -1)])
    base.gap_ms = 60
    base.save(tmp_path / "b.json")
    back = radar.Baseline.load(tmp_path / "b.json")
    assert back.fwd == base.fwd and back.rev == base.rev and back.d == base.d and back.gap_ms == 60
