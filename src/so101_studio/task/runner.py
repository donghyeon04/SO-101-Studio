"""작업 실행: 상태 머신 (system-architecture.md 5절).
IDLE -> PREPARE -> SCAN -> DECIDE -> PICK -> PLACE -> (물체 하나마다 다시 PREPARE) ... -> DONE
확인 기능이 있는 인식 방식(CheckableSource, 초음파)이면 DECIDE 뒤에 CHECK, 후보가 없을 때 RESCAN이 더해진다 (ultrasonic-spec.md 2절, REQ-025)."""
import contextlib
import math
import time
from collections.abc import Callable

from ..arm.skills import SAME_SPOT_MM
from ..core.events import EventBus
from ..core.types import DetectedObject, TaskEvent
from ..perception.ultrasonic.demo_match import MIN_CHORD_MM, match_demo
from .policy import choose, explain, reachable
from .trail import PoseTrail

MAX_CYCLES = 20  # 사이클 상한
MAX_CONSECUTIVE_FAILS = 3  # 같은 물체를 연속으로 이만큼 실패하면 끝낸다
MAX_DEMO_SKIPS = 6  # 시연 목록에 안 맞아 연속으로 이만큼 건너뛰면 끝낸다(후보를 지우지 않아 RESCAN이 끝없이 돌 수 있다)

OUT_OF_REACH_SPOT_MM = 40.0  # 확정 위치가 집기 범위 밖이던 자리 둘레: 레이더가 같은 물체를 새 id로 다시 내도 고르지 않는다


class TaskRunner:
    def __init__(self, skills, source, ws, bus: EventBus | None = None, zone: str = "right", accept_no_object: bool = False, arm=None, demo=None):
        self.skills, self.source, self.ws, self.zone = skills, source, ws, zone
        self.demo = demo  # core.config.DemoObjects: 확인 기능이 있는 인식 방식에서만 CHECK 결과를 목록과 맞춘다(11.3.6, 결정 0090). None이면 지금 동작
        self._used: set[str] = set()  # 놓기까지 ok인 시연 물체 id. 실행을 시작할 때 자리에 놓은 기억(skills.placed)이 있는 것으로 채운다
        self.arm = arm  # CHECK가 follow_path를 부를 ArmService. 확인 기능이 없는 인식 방식은 필요 없다
        self.accept_no_object = accept_no_object  # 물체 없이 동작만 보일 때(dry-run): 접촉이 없어도(no_object) 성공으로 보고 이어간다
        self.bus = bus or EventBus()
        self.state = "IDLE"
        self.skipped: dict[str, str] = {}  # 다시 집어도 소용없어 건너뛴 물체 -> 이유 (height_required)
        self._stop = False
        self._step_mode = False
        self._trail: PoseTrail | None = None
        self._auto_zones: list[tuple[float, float, float]] = []  # 전에 소스에 넘긴 배출 구역(소스 고유 영역과 구별한다)
        self._warned_rescan_cfg = False
        self._cand_ready = False  # check_candidate가 연결·확인 준비를 했는지
        self.wait_step: Callable[[], None] = lambda: None  # 단계별 모드에서 다음 단계를 기다리는 함수(CLI는 Enter, GUI는 step())
        # 멈춤 고리(ultrasonic-spec 8.9): pace(단계, 확인 단계 이름). 기본은 아무것도 안 한다. 기다리기는 GUI가 만든 함수가 하고 runner는 부르기만 한다
        self.pace: Callable[[str, str | None], None] = lambda step, stage: None
        self.prefetch_enabled = True  # False면 PLACE에서 prefetch를 부르지 않는다(설명 모드: 다음 SCAN이 실시간으로 돈다)

    def stop(self) -> None:
        self._stop = True
        self.skills.ctl.stop()

    def _emit(self, state: str, object_id: str | None = None, result: str | None = None, **detail) -> None:
        self.state = state
        self.bus.publish("task", TaskEvent(time.time(), state, object_id, result, detail))
        if self._step_mode and state not in ("DONE", "STOPPED", "FAULT"):
            self.wait_step()  # 상태가 바뀔 때마다 멈추고 다음 단계를 기다린다 (D3)

    def _tell_known(self, objs) -> None:
        """놓을 때 벌림이 아직 남은 물체에 부딪히지 않게 스캔한 물체를 팔에 알린다(`Skills.known_objects`, (x, y, 반경 mm=max(폭, 길이)/2), GUI와 같은 규칙).
        집은 물체는 `Skills.pick`이 장애물에서 뺀다. 매 스캔마다 다시 알려 옮겨 놓은 자리가 남지 않는다."""
        if hasattr(self.skills, "known_objects"):
            self.skills.known_objects = [(o.x_mm, o.y_mm, max(o.width_mm or 0.0, o.length_mm or 0.0) / 2.0) for o in objs]
            self.skills.known_height = {(o.x_mm, o.y_mm): o.height_mm for o in objs}  # 집은 뒤 옮길 때 이보다 높이 든다

    def _placed(self) -> dict:
        """방금 놓은 자리(x_mm, y_mm)와 손 방향(place_yaw_deg), 놓인 물체 각도(placed_angle_deg). 모르는 값은 뺀다: 놓인 물체를 다시 집을 때 각도로 쓴다."""
        sk = self.skills
        out = {"x_mm": getattr(sk, "last_place_xy", None) and sk.last_place_xy[0], "y_mm": getattr(sk, "last_place_xy", None) and sk.last_place_xy[1],
               "place_yaw_deg": getattr(sk, "last_place_yaw_deg", None), "placed_angle_deg": getattr(sk, "last_place_angle_deg", None)}
        return {k: round(v, 1) for k, v in out.items() if v is not None}

    def _stopped(self) -> bool:
        if self._stop:
            self._emit("STOPPED")
        return self._stop

    def _ok(self, r) -> bool:
        return r.status == "ok" or (self.accept_no_object and r.status == "no_object")

    def _end(self, end: str) -> dict:
        return {"picked": self.picked, "failed": self.failed, "cycles": self.cycles, "end": end, "skipped": dict(self.skipped)}

    def _fault(self, where: str) -> dict:
        self._emit("FAULT", result=where, detail_state=self.skills.ctl.state)
        return {"picked": self.picked, "failed": self.failed, "cycles": self.cycles, "end": "FAULT", "skipped": dict(self.skipped)}

    def _wait_pose(self, chk: bool):
        """대기 자세로 이동: 초음파면 레이더를 가리지 않는 radar_clear, 그 밖의 인식 방식은 park (결정 0039)."""
        return self.skills.radar_clear() if chk else self.skills.park()

    def _rescan_enabled(self) -> bool:
        try:
            return bool(self.source.cfg.radar.rescan_home)
        except AttributeError:  # 설정이 없는 인식 방식: 기본값(켬)으로 가되 한 번은 알린다(설정 오타가 조용히 묻히지 않게)
            if not self._warned_rescan_cfg:
                self._warned_rescan_cfg = True
                emit = getattr(getattr(self.skills, "ctl", None), "_emit", None)  # 이벤트 기록(없는 시험용 스킬은 건너뜀)
                if emit:
                    emit("task_config_warn", "WARN", "TASK-RESCAN-CFG-MISSING", {"detail": "rescan_home 설정이 없어 기본값(켬)으로 진행"})
            return True

    def refresh_ignore_zones(self) -> None:
        """배출 구역을 인식 소스의 ignore_zones로 넘긴다(소스가 따로 가진 영역은 남기고 전에 넘긴 배출 구역만 바꾼다). 실행 시작과 작업대 설정을 다시 읽을 때 부른다."""
        if not hasattr(self.source, "ignore_zones"):
            return
        auto = self.ws.ignore_zones() + (self.demo.ignore_zones(self.ws.safety_margin_mm) if self.demo else [])
        self.source.ignore_zones = [z for z in self.source.ignore_zones if z not in self._auto_zones] + auto
        self._auto_zones = auto

    def _begin_checkable(self) -> None:
        if self.arm is None:
            raise ValueError("확인 기능이 있는 인식 방식은 TaskRunner(arm=...)이 필요하다")
        if getattr(self.source, "bus", 1) is None:
            self.source.bus = self.bus  # us.* 이벤트가 Studio.bus로 나간다 (GUI가 구독)
        self.arm.set_sensor_offset(dict(self.source.cfg.arm_sensor_offset_mm))
        src = self.source
        if (lg := getattr(self.arm, "logger", None)) and getattr(src, "record_dir", 0) in (None, getattr(src, "_auto_record_dir", None)):
            src.record_dir = src._auto_record_dir = lg.dir  # 실행 폴더에 scans/·checks/ 원자료를 남긴다. 표시는 소스에 둔다: GUI는 다시 연결해도 소스를 그대로 쓰고 TaskRunner만 새로 만든다(정답 기록이 지정한 폴더는 건드리지 않는다)
        self.refresh_ignore_zones()
        self.source.begin_cycle()
        self._trail = getattr(self.arm, "trail", None) or PoseTrail(self.arm)  # 가상 ESP32가 쓰는 기록이 있으면 그것을 같이 쓴다
        self._trail.attach()
        self.source._links_fn = self._trail.links_at  # 레이더 팔 지우기를 늘 이번 실행 기록으로(실물은 실행마다 새 기록이라 조건을 달면 옛 기록으로 지운다, 8.9)

    def _check(self, cand):
        """(확정한 물체 또는 None, 상태). 상태: ok | empty | unreachable | aborted. aborted면 정지·fault라 작업을 끝내야 한다."""
        probe, last = self.source.start_check(cand), ...  # 첫 구간은 늘 pace를 부른다(stage가 None이어도)
        try:
            while (seg := probe.next_segment()) is not None:
                if seg.stage != last:  # 단계당 한 번(잘린 조각·당겨 다시 내기는 같은 이름이라 안 부른다)
                    last = seg.stage
                    self.pace("check", seg.stage)
                    if self._stop or getattr(self.arm.ctl, "state", None) in ("stopped", "fault"):  # 기다리는 동안 누른 정지·감시 정지
                        probe.abort()
                        return None, "aborted"
                poses = self.arm.follow_path(seg.points_mm, seg.tool_z_mm, seg.speed_mm_s, seg.yaw_deg)
                if self.arm.last_path.status not in ("ok", "ik_fail", "out_of_bounds"):  # stopped·fault·locked 등: ESP32에 stop을 보내고 끊는다
                    probe.abort()
                    return None, "aborted"
                probe.feed(poses, self.arm.last_path.status, self.arm.last_path.reason)  # 빈 목록 = 그 구간은 못 감(ik_fail·out_of_bounds)
        except BaseException:
            with contextlib.suppress(Exception):
                probe.abort()
            raise
        res = probe.result()
        return res, "ok" if res else getattr(probe, "status", "empty")

    def check_candidate(self, cand):
        """작업 실행 밖에서 CHECK 한 번(A1, ultrasonic-spec 8.6). (확정한 물체 또는 None, ok|empty|unreachable|aborted).
        처음 부를 때 한 번 run()과 같은 순서로 connect()·_begin_checkable(). reachable() 거르기는 하지 않는다(집지 않고 확인 정확도만 잰다).
        다 쓰면 부르는 쪽이 self._trail.detach()."""
        if not self._cand_ready:
            self.source.connect()
            self._begin_checkable()
            self._cand_ready = True
        return self._check(cand)

    def _demo_object(self, res: DetectedObject):
        """CHECK 결과를 시연 목록과 맞춘다. (맞춘 DetectedObject | None, 목록 항목 | None, match_demo의 info). 크기는 목록, 위치·신뢰도는 CHECK 값(모호하면 낮춘다).
        목록 밖(foreign)이거나 이미 옮긴 물체로 맞은(already_moved: 놓은 것은 후보에서 빠지므로 오인식) 후보는 아직 안 쓴 것 가운데 오차가 가장 작은 물체로 본다
        (2026-12-04 사용자 결정, 허용 오차 밖이어도). 한 현만 잡힌 후보(one_chord)도 안 쓴 것 가운데 고른다(_one_chord). 이때 항목에 measured=True: 실제 폭은 모른다."""
        info: dict = {}
        m = match_demo(res, self.demo.objects, self._used, info=info, **self.demo.match)
        if m is None and info.get("reason") in ("foreign", "already_moved") and (free := [o for o in self.demo.objects if o["id"] not in self._used]):
            best = min(free, key=lambda o: info["errors"][o["id"]])
            m = match_demo(res, [best], set(), **{**self.demo.match, "chord_tol_mm": math.inf})  # 쥐는 각은 고른 물체 크기로 다시 맞춘다
            info.update(fallback="nearest_unused", event="US-MATCH-FALLBACK")
        elif m is None and info.get("reason") == "one_chord" and max(info["c3"], info["c4"]) >= MIN_CHORD_MM and (free := [o for o in self.demo.objects if o["id"] not in self._used]):
            m = self._one_chord(free, info)
        elif m is not None and info.get("event") == "US-MATCH-AMBIG":  # 이미 안 쓴 것 가운데 오차 최소다: 기록만 남긴다
            info.update(reason="ambiguous", fallback="nearest_unused")
        if code := info.get("event"):  # US-MATCH-AMBIG | US-MATCH-SKIP: match_demo는 순수 함수라 발행은 여기서
            emit = getattr(getattr(self.skills, "ctl", None), "_emit", None)
            if emit:
                emit("us_match", "INFO" if code == "US-MATCH-FALLBACK" else "WARN", code, {"candidate": res.id, "matched": m and m[0], **{k: info.get(k) for k in ("reason", "fallback", "c3", "c4", "phi", "errors", "chord_mm", "distances") if k in info}})
        if m is None:
            return None, None, info
        item = next(o for o in self.demo.objects if o["id"] == m[0])
        if info.get("event") == "US-MATCH-FALLBACK":
            item = {**item, "measured": True}
        angle = m[1]
        if angle is None and item["width_mm"] != item["length_mm"]:  # 직사각형에 각도가 없으면 집기가 0°로 보고 긴 변으로 벌린다: 긴 현 쪽 축(L3는 φ, L4는 φ+90°)
            angle = ((res.angle_deg or 0.0) + (90 if res.width_mm > res.length_mm else 0)) % 180
            emit = getattr(getattr(self.skills, "ctl", None), "_emit", None)
            if emit and min(res.width_mm, res.length_mm) >= MIN_CHORD_MM:  # 한 현(c > (폭+대각선)/2, 잰 선이 긴 변을 따라감)은 예상한 경우다. 그 밖은 남긴다
                emit("us_match", "WARN", "US-MATCH-NO-ANGLE", {"candidate": res.id, "matched": item["id"], "c3": res.length_mm, "c4": res.width_mm, "phi": res.angle_deg, "angle_deg": angle})
        return DetectedObject(id=item["id"], x_mm=res.x_mm, y_mm=res.y_mm, angle_deg=angle, width_mm=float(item["width_mm"]), length_mm=float(item["length_mm"]),
                              confidence=max(res.confidence + info.get("confidence_delta", 0.0), 0.0), source=res.source, height_mm=float(item["height_mm"])), item, info

    @staticmethod
    def _one_chord(free: list[dict], info: dict) -> tuple[str, float]:
        """잰 현 c 하나로 고른다: c가 [폭, 대각선]에 드는 것 가운데 |c - 폭|이 최소, 드는 것이 없으면 그 구간까지 거리 최소. 긴 축은 잰 선에 수직(L3는 φ, L4는 φ+90°)."""
        c = max(info["c3"], info["c4"])
        gap = {o["id"]: max(o["width_mm"] - c, c - math.hypot(o["width_mm"], o["length_mm"]), 0.0) for o in free}  # 구간까지 거리(안이면 0)
        best = min(free, key=lambda o: (gap[o["id"]], abs(c - o["width_mm"])))
        info.update(fallback="nearest_unused", event="US-MATCH-FALLBACK", chord_mm=round(c, 1),
                    distances={o["id"]: {"range_gap_mm": round(gap[o["id"]], 1), "width_diff_mm": round(abs(c - o["width_mm"]), 1)} for o in free})
        return best["id"], ((info["phi"] or 0.0) + (90 if c == info["c3"] else 0)) % 180

    def _pick(self, obj, item):
        if item is None:
            return self.skills.pick(obj, self.skills.place_targets(zone=self.zone))
        extra = {"measured": True} if item.get("measured") else {}
        return self.skills.pick(obj, [(item["slot"]["x_mm"], item["slot"]["y_mm"])], width_only=True, **extra)

    def _skip(self, obj, r) -> None:
        """다시 집어도 소용없는 이유(height_required)로 이 물체를 건너뛴다: 이유를 PICK 이벤트에 남기고 이번 작업에서는 다시 고르지 않는다 (GUI가 보인다)."""
        self.skipped[obj.id] = getattr(r, "reason", None) or r.status
        self._emit("PICK", obj.id, result=r.status, duration_s=r.duration_s, reason=self.skipped[obj.id])

    def _recheck_height(self, obj):
        """높이를 모르거나(height_required) 수직 집기가 no_object였던 후보를 한 번 더 CHECK한다. (새 물체 또는 None, 작업을 끝낼 결과 dict 또는 None)."""
        self._emit("CHECK", obj.id, reason="height_recheck")
        if self._stopped():
            return None, self._end("STOPPED")
        t0 = time.time()
        res, status = self._check(obj)
        if status == "aborted":
            return None, (self._end("STOPPED") if self._stopped() else self._fault("check"))
        self._emit("CHECK", obj.id, result=status, duration_s=time.time() - t0, reason="height_recheck")
        self.pace("check_done", None)
        return res, None

    def run(self, step_mode: bool = False) -> dict:
        self._step_mode, self._stop = step_mode, False
        self.picked, self.failed, self.cycles, self.skipped = [], [], 0, {}
        self._far: list[tuple[float, float]] = []  # 이번 실행에서 확정 위치가 집기 범위 밖이던 후보·확정 자리. 옮겨 놓은 물체를 다시 보려면 실행을 다시 시작한다
        self.source.connect()
        chk = hasattr(self.source, "start_check")
        self._used = {o["id"] for o in (self.demo.objects if self.demo else [])  # 같은 세션의 앞 실행이 놓은 물체가 있는 자리는 쓴 것으로(12-04 실물: A 자리에 두 번 놓음)
                      if any(math.dist(p[:2], (o["slot"]["x_mm"], o["slot"]["y_mm"])) <= SAME_SPOT_MM for p in getattr(self.skills, "placed", []))}
        if chk and self.demo and len(self._used) == len(self.demo.objects):  # 남은 자리가 없다: 팔을 움직이지 않고 끝낸다. 판을 치웠으면 ArmService.forget_placed()
            self._emit("DONE", result="no_demo_match", reason="demo_slots_full")
            return self._end("no_demo_match")
        if chk:
            self._begin_checkable()
        try:
            return self._loop(chk)
        finally:
            if self._trail is not None:
                self._trail.detach()

    def _loop(self, chk: bool) -> dict:
        fails, drops, rescan_next = {}, 0, False  # drops: 이번 실행에서 놓기 직전 떨어뜨린 수(6.6 쥠 다시 확인)
        misses = 0  # 시연 목록에 안 맞아 연속으로 건너뛴 CHECK 수
        prepare = True  # 초음파는 radar_clear로 가는 PREPARE를 첫 사이클·RESCAN·집기 실패 뒤에만 한다. PLACE 뒤에는 바로 SCAN (system-architecture 5절)
        while True:
            if self.cycles >= MAX_CYCLES:
                self._emit("DONE", result="cycle_limit")
                return self._end("cycle_limit")
            if prepare or not chk:
                self._emit("PREPARE")
                if self._stopped():
                    return self._end("STOPPED")
                if self._wait_pose(chk).status != "ok":
                    return self._fault("radar_clear" if chk else "park")
                prepare = False
            self._emit("SCAN")
            if rescan_next:  # 떨어뜨린 뒤: 놓는 동안 돌린 prefetch 바퀴(물체가 손에 있을 때)는 버리고 새로 돈다
                if rescan_next == "drain":
                    self.source.scan()  # 아직 도는 prefetch를 끝까지 받는다(받지 않고 rescan하면 옛 바퀴 값이 섞이거나 기다림이 시간을 넘긴다)
                scan = self.source.rescan()
            else:
                scan = self.source.scan()
            rescan_next = False
            self._tell_known(scan.objects)
            self.pace("scan", None)
            dropped, rescanned = set(), False  # dropped: 이번 스캔에서 확인에 실패해 뺀 후보
            while True:
                if chk and self.source.give_up:
                    self._emit("DONE", result="give_up")
                    return self._end("give_up")
                objs = [o for o in scan.objects if o.id not in dropped and o.id not in self.skipped
                        and not any(math.dist((o.x_mm, o.y_mm), p) <= OUT_OF_REACH_SPOT_MM for p in self._far)]
                # 확인 전 레이더 후보는 가까운 면 쪽으로 치우쳐 실제보다 멀게 보인다: 최대 반경에 여유를 두고 고르고, 집는 범위는 CHECK 뒤 확정 위치로 다시 본다 (REQ-065)
                x_max = self.demo.pick_x_max_mm if chk and self.demo else None  # 놓는 구역 쪽 후보는 CHECK하지 않는다(11.3.6)
                obj, item = choose(objs, self.ws, unconfirmed=chk, x_max_mm=x_max), None  # item: 맞춘 시연 목록 항목
                self._emit("DECIDE", detail_n=len(objs), scan_s=scan.duration_s, **explain(objs, self.ws, obj, unconfirmed=chk, x_max_mm=x_max))
                if obj is None:
                    if chk and not rescanned and self._rescan_enabled():  # 연달아 두 번은 안 한다
                        rescanned = True
                        self._emit("RESCAN")
                        if self._stopped():
                            return self._end("STOPPED")
                        if self._wait_pose(chk).status != "ok":  # 확인하러 갔던 팔이 레이더 정면을 가리지 않게 PREPARE와 같은 자세로
                            return self._fault("radar_clear")
                        scan, dropped = self.source.rescan(), set()
                        self.pace("scan", None)
                        continue
                    self._emit("DONE", result="no_objects")
                    return self._end("no_objects")
                was_rescanned, rescanned = rescanned, False
                if not chk:
                    break
                self._emit("CHECK", obj.id)
                if self._stopped():
                    return self._end("STOPPED")
                t0 = time.time()
                res, status = self._check(obj)
                if status == "aborted":
                    return self._end("STOPPED") if self._stopped() else self._fault("check")
                if res is not None and not reachable(res, self.ws):  # 확정 위치가 집기 범위 밖: 집지 않고 그 자리를 다시 확인하지 않는다
                    self._far += [(obj.x_mm, obj.y_mm), (res.x_mm, res.y_mm)]  # 둘 다: 레이더 후보는 확정 위치와 40mm 가까이 어긋난다
                    res, status = None, "unreachable"
                detail = {}
                if res is not None and self.demo is not None:
                    res, item, info = self._demo_object(res)
                    detail = {"demo_id": item and item["id"]}  # None = 놓을 시연 자리가 없어 건너뜀(status는 ok 그대로)
                    if info.get("reason"):
                        detail["demo_reason"] = info["reason"]  # already_moved | one_chord | foreign | ambiguous (fallback이 붙으면 집는다)
                    if info.get("fallback"):
                        detail.update(fallback=info["fallback"], errors={k: round(v, 1) for k, v in info.get("errors", {}).items()},
                                      **{k: info[k] for k in ("chord_mm", "distances") if k in info})
                    misses = 0 if item else misses + 1
                    if item is None:
                        rescanned = was_rescanned  # 후보를 지우지 않으니 건너뜀은 RESCAN을 다시 열지 않는다
                self._emit("CHECK", obj.id, result=status, duration_s=time.time() - t0, **detail)
                self.pace("check_done", None)
                if res is not None:
                    obj = res
                    break
                if misses >= MAX_DEMO_SKIPS:
                    self._emit("DONE", result="no_demo_match")
                    return self._end("no_demo_match")
                dropped.add(obj.id)  # 물체가 없거나 못 갔다: 이 후보를 빼고 남은 후보로 다시 DECIDE
            self.cycles += 1
            self._emit("PICK", obj.id)
            self.pace("pick", None)  # 기다리는 동안 누른 정지를 집기 전에 본다
            if self._stopped():
                return self._end("STOPPED")
            r = self._pick(obj, item)
            retry = True
            if not self._ok(r):  # 재시도 1회
                if self._stop:
                    self._stopped()
                    return self._end("STOPPED")
                if self.skills.ctl.state == "fault":
                    return self._fault("pick")
                if chk and (r.status == "height_required" or (r.status == "no_object" and getattr(self.skills, "last_pick_tilted", None) is False)):
                    obj2, ended = self._recheck_height(obj)  # 수직으로만 집는 후보는 한 번 더 CHECK해 높이를 다시 잰다 (결정 0052)
                    if ended is not None:
                        return ended
                    if obj2 is not None and item is not None:
                        obj2, item2, _ = self._demo_object(obj2)
                        item = item2 or item
                    if obj2 is None:  # 다시 CHECK에서 물체가 없다/못 갔다: 같은 후보로 다시 집지 않고 실패로 센다
                        retry = False
                    else:
                        obj = obj2
                elif r.status == "height_required":  # 수동 입력은 다시 집어도 같은 결과다(높이는 사람이 준다): 이유와 함께 건너뛴다
                    retry = False
                    self._skip(obj, r)
                    continue
                if retry:
                    r = self._pick(obj, item)
            if not self._ok(r):
                fails[obj.id] = fails.get(obj.id, 0) + 1
                self.failed.append(obj.id)
                if chk:
                    self.source.note_failure(obj.x_mm, obj.y_mm)
                    prepare = True  # 집기 실패 뒤에는 대기 자세로 돌아가 다시 본다
                self._emit("PICK", obj.id, result=r.status, duration_s=r.duration_s)
                if fails[obj.id] >= MAX_CONSECUTIVE_FAILS:
                    self._emit("DONE", obj.id, result="repeated_failure")
                    return self._end("repeated_failure")
                continue
            if self._stopped():
                return self._end("STOPPED")
            self._emit("PLACE", obj.id)
            prefetched = chk and self.prefetch_enabled
            if prefetched:
                self.source.prefetch(self._trail.links_at)  # 놓는 동안 레이더가 다음 후보를 미리 찾는다
            r = self.skills.place(self.zone) if item is None else self.skills.place_at(item["slot"]["x_mm"], item["slot"]["y_mm"], yaw=item["slot"]["yaw_deg"])
            if r.status == "stopped" and (r.reason or "").startswith("dropped"):  # 운반 중 빠졌다(6.6): FAULT가 아니다
                if self._stopped():
                    return self._end("STOPPED")
                drops += 1
                self.failed.append(obj.id)  # 결과 요약에 남긴다
                self._emit("PLACE", obj.id, result="dropped", duration_s=r.duration_s)
                if drops >= MAX_CONSECUTIVE_FAILS:  # 초음파 물체 id는 스캔마다 바뀌어 물체별로 세지 못한다
                    self._emit("DONE", obj.id, result="repeated_drop")
                    return self._end("repeated_drop")
                if chk:
                    prepare, rescan_next = True, ("drain" if prefetched else True)  # 대기 자세로 가서 떨어진 물체를 다시 찾는다(떨어진 자리는 집은 자리가 아니라 note_failure는 부르지 않는다)
                else:
                    self.skipped[obj.id] = "dropped"  # 수동은 옛 좌표로 다시 고르지 않는다
                continue
            if r.status != "ok":
                return self._fault("place")
            fails.pop(obj.id, None)
            self.picked.append(obj.id)
            if item is not None:
                self._used.add(item["id"])
            self.source.notify_picked(obj.id)
            self._emit("PLACE", obj.id, result="ok", duration_s=r.duration_s, **self._placed())
