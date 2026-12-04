"""레이더 처리 (ultrasonic-spec 5절): 기준값, 바퀴 합치기, 팔 지우기, 후보. 시리얼·시계를 모르는 순수 함수."""
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Pass:
    dir: int  # 1 = 각도 증가
    meas: list  # (t_ns, 명령 각도, d_mm 또는 None)
    shift: dict | None = None  # 명령 각도 -> (읽은 실제 각도 - 명령 각도). 서보가 각도를 읽어 줄 때만(7절 ang)


@dataclass
class Candidate:
    x: float
    y: float
    servo_deg: float  # 대표 각도
    dist_mm: float  # 대표 거리(앞면까지)
    arc_len: int  # 호를 이룬 각도 수


@dataclass
class Baseline:
    d: dict  # 각도 -> mm, None = 600 안에 메아리 없음 (정·역 합친 기준값 base)
    unstable: set
    fwd: dict | None = None  # 정방향 바퀴만의 기준값 base_fwd (없으면 방향을 구분하지 않는 옛 기준값)
    rev: dict | None = None  # 역방향 바퀴만의 기준값 base_rev
    gap_ms: int | None = None  # 이 기준값을 만들 때의 회전 측정 간격(radar_gap_ms). 없으면(옛 기준값) 간격을 모른다

    def offset(self, direction: int, a) -> float:
        """그 방향 바퀴의 어긋남(base_dir - base). 방향별 값이 없거나 한쪽이 응답 없음이면 0."""
        per = self.fwd if direction > 0 else self.rev
        if per is None or per.get(a) is None or self.d.get(a) is None:
            return 0.0
        return per[a] - self.d[a]

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        j = {"d": {str(a): v for a, v in self.d.items()}, "unstable": sorted(self.unstable), "gap_ms": self.gap_ms}
        if self.fwd is not None:
            j["fwd"], j["rev"] = ({str(a): v for a, v in m.items()} for m in (self.fwd, self.rev))
        Path(path).write_text(json.dumps(j), encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Baseline":
        j = json.loads(Path(path).read_text(encoding="utf-8"))
        per = lambda k: {int(a): v for a, v in j[k].items()} if k in j else None
        return cls({int(a): v for a, v in j["d"].items()}, set(j["unstable"]), per("fwd"), per("rev"), j.get("gap_ms"))


def azimuth_deg(cfg, servo_deg: float) -> float:
    return cfg.radar.heading_deg + (servo_deg - 90)


def polar(cfg, servo_deg: float, dist_mm: float) -> tuple[float, float]:
    st, az = cfg.radar.station_mm, math.radians(azimuth_deg(cfg, servo_deg))
    d = cfg.radar.face_offset_mm + dist_mm  # 거리는 송수신기 앞면에서 잰다(결정 0067)
    return st.x + d * math.cos(az), st.y + d * math.sin(az)


def make_baseline(passes: list[Pass]) -> Baseline:
    """빈 작업대 여러 바퀴의 기준값(ultrasonic-spec 5절 1). 방향별 중앙값 base_fwd·base_rev와 둘의 중앙값 base.
    같은 방향 바퀴끼리 차이가 20mm를 넘는 각도만 불안정이다(서보 지연이 방향별로 값을 밀기 때문에 방향이 다른 바퀴는 비교하지 않는다)."""
    vals: dict = {1: {}, -1: {}}
    for p in passes:
        for _, a, d in p.meas:
            vals[1 if p.dir > 0 else -1].setdefault(a, []).append(d)
    per, unstable = {}, set()
    for direction, by_angle in vals.items():
        med = {}
        for a, v in by_angle.items():
            found = [x for x in v if x is not None]
            med[a] = statistics.median(found) if found else None
            if found and (max(found) - min(found) > 20 or (len(found) < len(v) and len(found) < 2)):
                unstable.add(a)
        per[direction] = med
    fwd, rev = per[1], per[-1]
    base = {}
    for a in sorted(set(fwd) | set(rev)):
        found = [m[a] for m in (fwd, rev) if m.get(a) is not None]
        base[a] = statistics.median(found) if found else None
    return Baseline(base, unstable, fwd, rev)


def mask_arm(meas, links_fn, cfg, shift=None) -> tuple[list, set]:
    """그 측정 시각의 팔 링크 점 방위 ±(빔 반각+arm_mask_deg), 거리 차 arm_mask_mm 안이면 버린다."""
    if links_fn is None:
        return list(meas), set()
    st, lim = cfg.radar.station_mm, cfg.beam_half_deg + cfg.radar.arm_mask_deg
    kept, masked = [], set()
    for t, a, d in meas:
        hide = False
        if d is not None:
            az = azimuth_deg(cfg, a + (shift or {}).get(a, 0.0))
            for x, y in links_fn(t):
                bearing = math.degrees(math.atan2(y - st.y, x - st.x))
                diff = (bearing - az + 180) % 360 - 180
                if abs(diff) <= lim and abs(math.hypot(x - st.x, y - st.y) - cfg.radar.face_offset_mm - d) <= cfg.radar.arm_mask_mm:
                    hide = True
                    break
        if hide:
            masked.add(a)
        else:
            kept.append((t, a, d))
    return kept, masked


def combine(passes: list[Pass], links_fn, cfg, base: Baseline | None = None) -> tuple[dict, dict]:
    """각도별 중앙값(응답 없음·지운 측정은 빼고 센다). 값이 없으면 None. raw = 각도별 바퀴 값, 지운 각도.
    base가 방향별 값을 가졌으면 먼저 각 바퀴 값에서 그 방향의 어긋남(base_dir - base)을 뺀다(spec 5절 2)."""
    per: dict = {}
    per_raw: dict = {}  # 지우기 전 바퀴 값: 그림자 판정(find_shadows)이 지운 각도에서도 길어짐·사라짐을 본다
    masked_all: set = set()
    for p in passes:
        kept, masked = mask_arm(p.meas, links_fn, cfg, p.shift)
        masked_all |= masked
        for _, a, d in p.meas:
            per_raw.setdefault(a, []).append(d if d is None or base is None else d - base.offset(p.dir, a))
        for _, a, d in kept:
            per.setdefault(a, []).append(d if d is None or base is None else d - base.offset(p.dir, a))
        for a in masked:
            per.setdefault(a, [])
    out = {}
    for a, v in per.items():
        found = [x for x in v if x is not None]
        out[a] = statistics.median(found) if found else None
    offs: dict = {}
    for p in passes:
        for a, o in (p.shift or {}).items():
            offs.setdefault(a, []).append(o)
    shift = {a: statistics.median(v) for a, v in offs.items()}
    return out, {"per_angle": {a: v for a, v in per.items()}, "per_raw": per_raw, "masked": sorted(masked_all), "shift": shift}


def find_candidates(vals: dict, base: Baseline, cfg, shift=None) -> tuple[list[Candidate], list]:
    """기준값보다 dip_mm 이상 가까운 이웃 각도 호 -> 붙어 있는 호 합침 -> 후보. 두 번째 값은 호 목록(raw용)."""
    r = cfg.radar
    step = r.sweep.step_deg
    angles = sorted(vals)
    shift = shift or {}

    def is_dip(a):
        d = vals[a]
        if d is None or a in base.unstable:
            return False
        b = base.d.get(a)
        return (r.max_mm if b is None else b) - d >= r.dip_mm

    arcs, run = [], []

    def close():
        if len(run) >= r.min_arc:
            arcs.append({"first": run[0], "last": run[-1],
                             "center": (run[0] + run[-1]) / 2 + statistics.mean(shift.get(a, 0.0) for a in run),
                             "d": statistics.median(vals[a] for a in run)})

    for a in angles:
        if is_dip(a) and run and a - run[-1] == step and abs(vals[a] - vals[run[-1]]) <= r.split_mm:
            run.append(a)
            continue
        close()
        run = [a] if is_dip(a) else []
    close()

    groups: list[list[dict]] = []
    for arc in arcs:
        if groups:
            prev = groups[-1][-1]
            gap_ok = arc["first"] - prev["last"] <= 2 * step  # 응답 없음 한 칸은 이웃으로 본다
            px, py = polar(cfg, prev["center"], prev["d"])
            ax, ay = polar(cfg, arc["center"], arc["d"])
            if gap_ok and math.hypot(px - ax, py - ay) <= r.merge_mm:
                groups[-1].append(arc)
                continue
        groups.append([arc])

    cands = []
    for g in groups:
        ang = statistics.mean(a["center"] for a in g)
        dist = statistics.mean(a["d"] for a in g)
        x, y = polar(cfg, ang, dist + r.range_offset_mm)
        cands.append(Candidate(x, y, ang, dist, sum(a["last"] - a["first"] + step for a in g) // step))
    return cands, arcs


def find_shadows(per_angle: dict, vals: dict, base: Baseline, cfg, shift=None, arcs=(), per_raw=None) -> list[dict]:
    """그림자 호: 기준에 있던 메아리가 크게 길어졌거나 사라진 이웃 각도. 45°로 놓인 면은 소리를 옆으로 튕겨 앞면 메아리가 없다
    (실물 12-04 152035: 기준 300~348이 559~566). per_angle = combine의 raw (빈 목록 = 팔로 지워 모름, None만 = 사라짐).
    팔로 지운 각도(per_angle 빈 목록)는 지우기 전 바퀴 값(per_raw)의 중앙값으로 본다: RESCAN은 기준값을 잴 때와 같은 자세라 팔 반사가 기준과 같고(빈 판),
    물체가 앞을 막으면 그 반사가 사라지거나 길어진다. 불안정 각도에서 호를 끊고, 가까워진 호(arcs)에 붙은 호는 그 물체의 가장자리라 버린다. 거리는 알 수 없다."""
    r = cfg.radar
    rise = r.get("shadow_rise_mm")
    if not rise:  # 없음·0 = 끔
        return []
    step, shift = r.sweep.step_deg, shift or {}

    def lost(a):
        b = base.d.get(a)
        lst = per_angle.get(a) or (per_raw or {}).get(a)
        if b is None or b > r.shadow_base_max_mm or a in base.unstable or not lst:
            return False
        found = [x for x in lst if x is not None]
        return not found or statistics.median(found) - b >= rise

    runs = []
    for a in sorted(vals):
        if not lost(a):
            continue
        if runs and a - runs[-1][-1] == step:
            runs[-1].append(a)
        else:
            runs.append([a])
    return [{"first": g[0], "last": g[-1], "center": (g[0] + g[-1]) / 2 + statistics.mean(shift.get(a, 0.0) for a in g),
             "d": statistics.median(base.d[a] for a in g)}
            for g in runs if len(g) >= r.shadow_min_arc
            and not any(g[0] - step <= c["last"] and c["first"] <= g[-1] + step for c in arcs)]
