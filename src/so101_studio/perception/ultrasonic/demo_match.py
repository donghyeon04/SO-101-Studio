"""CHECK 결과를 시연 물체 목록과 현 모델로 맞춘다 (arm-software-spec.md 11.3.6, 결정 0090). 순수 함수."""
import math

MIN_CHORD_MM = 15.0  # 이보다 짧은 현(목록 최소 폭 30의 절반)은 못 잰 선: L4를 못 가면 size()가 0 근처(0.97, 12-04 실물)가 되기도 한다


def _chord(w, length, beta_deg):
    """중심을 지나고 긴 축에서 beta 돌아간 방향의 현 길이."""
    b = math.radians(beta_deg)
    return min(side / abs(f) for side, f in ((length, math.cos(b)), (w, math.sin(b))) if abs(f) > 1e-9)


def match_demo(check_result, objects, used, *, chord_tol_mm=12.0, ambiguous_mm=3.0, angle_step_deg=5, info=None):
    """(id, angle_deg) 또는 None(건너뜀). check_result: CHECK의 DetectedObject, objects: demo_objects.yaml의 목록(dict).

    angle_deg는 긴 축 방향(정사각형은 면 방향) 0~180, None = 모른다. info(dict)를 주면 event(None | US-MATCH-AMBIG |
    US-MATCH-SKIP), reason, confidence_delta, c3, c4, phi, errors{id: e}를 채운다. 이벤트 발행과 신뢰도 반영은 호출자 몫이다.
    """
    info = {} if info is None else info
    c3, c4, phi = check_result.length_mm, check_result.width_mm, check_result.angle_deg  # c3=L3(φ), c4=L4(φ+90°)
    info.update(event=None, reason=None, confidence_delta=0.0, c3=c3, c4=c4, phi=phi, errors={})

    def skip(reason):
        info.update(event="US-MATCH-SKIP", reason=reason)

    if min(c3, c4) < MIN_CHORD_MM:
        c = max(c3, c4)
        fit = [o for o in objects if o["id"] not in used
               and o["width_mm"] <= c <= math.hypot(o["width_mm"], o["length_mm"])]
        if len(fit) != 1:
            return skip("one_chord")
        w, length = fit[0]["width_mm"], fit[0]["length_mm"]
        if w == length or c > (w + math.hypot(w, length)) / 2:  # 정사각형, 또는 폭 면을 지난 선이라 보기 어려움
            return fit[0]["id"], None
        # 잰 선에 수직으로 긴 축(2026-12-04 사용자 결정). L3는 φ, L4는 φ+90° 방향
        return fit[0]["id"], ((phi or 0.0) + (90 if c == c3 else 0)) % 180

    base = phi or 0.0  # φ를 모르면 CHECK도 선을 0°/90°로 갔다

    def error(o, t):
        w, length = o["width_mm"], o["length_mm"]
        return abs(c3 - _chord(w, length, base - t)) + abs(c4 - _chord(w, length, base + 90 - t))

    def off(t):  # θ와 φ의 각도 차(180° 주기)
        return abs((t - base + 90) % 180 - 90)

    thetas = range(0, 180, angle_step_deg)
    # 같은 오차의 θ가 여럿이면 φ에 가까운 쪽
    best = {o["id"]: min(thetas, key=lambda t: (round(error(o, t), 6), off(t))) for o in objects}
    errors = info["errors"] = {o["id"]: error(o, best[o["id"]]) for o in objects}
    fits = sorted((o for o in objects if o["id"] not in used and errors[o["id"]] <= chord_tol_mm),
                  key=lambda o: errors[o["id"]])
    if not fits:
        return skip("already_moved" if any(errors[i] <= chord_tol_mm for i in used if i in errors) else "foreign")
    o = fits[0]
    # 둘째 물체는 e가 chord_tol_mm 밖이어도 비교한다(11.3.6 "가장 좋은 물체와 둘째 물체의 e 차이")
    others = [errors[p["id"]] for p in objects if p is not o and p["id"] not in used]
    if others and min(others) - errors[o["id"]] <= ambiguous_mm:
        info.update(event="US-MATCH-AMBIG", confidence_delta=-0.2)
    theta = best[o["id"]]
    if o["width_mm"] == o["length_mm"]:  # 정사각형: 90° 주기
        delta = abs((theta - base + 45) % 90 - 45)
        angle = (base if delta < 22.5 else base + 45) % 90
    else:
        # R <= 0.3(angle_deg 없음)이면 CHECK는 0°/90° 선을 갔고 θ와 180° − θ를 못 가른다: 긴 현 쪽 축이 긴 축이다.
        # None으로 주면 집기가 0°로 보고 긴 변으로 벌린다(12-04 실물 121932 us-2)
        angle = float(theta) if phi is not None else (90.0 if c4 > c3 else 0.0)
    return o["id"], angle
