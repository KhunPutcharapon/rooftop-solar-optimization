"""
solvers/sa.py — Simulated Annealing: ปรับคำตอบทีละนิด รับคำตอบที่แย่กว่าได้บ้าง เพื่อหนีจุดที่ติดอยู่

คำตอบ  = ชุดของ candidate ที่เลือกวาง (ไม่ทับกัน ทุกแผงเดินถึงได้)
เริ่มจาก = คำตอบของ Greedy (ค่าเริ่มต้น) หรือหลังคาว่าง

การเปลี่ยนคำตอบ (move) 1 ครั้ง สุ่มเลือก 1 แบบ
    add       เพิ่มแผง 1 แผงในที่ว่าง (สุ่มตำแหน่ง)
    remove    ถอดแผง 1 แผง
    shift     ย้ายแผง 1 แผงไปตำแหน่งที่ทับที่เดิมบางส่วน = เลื่อน 1-3 ช่อง หรือหมุนแนว
    relocate  ถอดแผง 1 แผง แล้วไปวางที่อื่นบนหลังคา (สุ่มตำแหน่ง)
    ถ้า move ทำให้แผงทับกันหรือทางเดินขาด -> ไม่นับ (คำตอบเดิม)

รับคำตอบใหม่
    ΔNPV ≥ 0               -> รับเสมอ
    ΔNPV < 0               -> รับด้วยความน่าจะเป็น e^(ΔNPV / T)
    อุณหภูมิ T เริ่มที่ T0 แล้วลดแบบ T = α·T ทุกรอบ จนเหลือ T0 × t_end_ratio ในรอบสุดท้าย
    T0 ตั้งอัตโนมัติ: สุ่ม move จากคำตอบเริ่มต้น แล้วเลือก T0 ให้ move ที่แย่ลง "โดยเฉลี่ย"
    ถูกรับด้วยความน่าจะเป็น p0 (ค่าเริ่มต้น 0.005)  ->  T0 = −mean(|ΔNPV<0|) / ln(p0)
    ค่า p0 และจำนวนรอบเลือกจากการลองบนหลังคา seed 101/201/301/401 (p0 = 0.5 ... 0.001, รอบ x1 / x4)

ΔNPV คำนวณจาก (จำนวนแผง, ไฟรวม, จำนวนแถวราง) ที่เปลี่ยน ไม่ต้องคิดใหม่ทั้งหลังคา
    ΔR ของการเพิ่มแผง j = 1 − [มีแผงชิดซ้าย] − [มีแผงชิดขวา]   (แบบเดียวกับ Greedy)

มีความสุ่ม: ใช้ seed (1-30 ในการทดลอง) -> seed เดียวกันได้ผลเดิม

รัน test: python3 -m solvers.sa   (รันจากโฟลเดอร์ rooftop-solar-optimization)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from candidates import Panel
from economics import EconParams, npv
from solvers import SolveResult
from solvers.greedy import run_neighbors
from walkway import WalkwayChecker

MOVES = ("add", "remove", "shift", "relocate")
FREE_TRIES = 20              # add / relocate: สุ่มหาที่ว่างได้กี่ครั้ง


@dataclass
class SAParams:
    max_iter: int = 120_000           # จำนวนรอบ (1 รอบ = ลอง 1 move)
    p0: float = 0.005                 # ความน่าจะเป็นที่จะรับ move ที่แย่ลงโดยเฉลี่ย ตอนเริ่ม
                                      # (move ที่แย่ลงส่วนใหญ่คือถอดแผงทั้งแผง เสียหลายหมื่นบาท
                                      #  ตั้งต่ำไว้ให้รับแค่ move ที่แย่ลงเล็กน้อย เช่น เลื่อนแผง)
    t_end_ratio: float = 1e-3         # T สุดท้าย = T0 × t_end_ratio
    move_prob: tuple[float, float, float, float] = (0.25, 0.20, 0.40, 0.15)   # add/remove/shift/relocate
    init: str = "greedy"              # "greedy" หรือ "empty"
    log_every: int = 500              # บันทึกเส้นการลู่เข้าทุก ๆ กี่รอบ


def default_params(size: int) -> SAParams:
    """จำนวนรอบตามขนาดหลังคา (หลังคาใหญ่มี candidate มากกว่า ต้องลองมากกว่า)"""
    return SAParams(max_iter=120_000 if size <= 20 else 240_000)


# =============================================================================
# State — คำตอบปัจจุบัน + ข้อมูลที่ใช้คำนวณ ΔNPV เร็ว ๆ
# =============================================================================
class _State:
    def __init__(self, roof: np.ndarray, cands: list[Panel], prm: EconParams, checker: WalkwayChecker):
        self.cands = cands
        self.prm = prm
        self.checker = checker
        left, right = run_neighbors(cands)
        self.left = left
        self.right = right
        self.owner = np.full(roof.shape, -1, dtype=np.int32)   # ช่องนี้แผง index ไหนทับอยู่
        self.placed = np.zeros(len(cands), dtype=bool)
        self.sel: list[int] = []                               # index ของแผงที่วาง
        self.pos: dict[int, int] = {}                          # index -> ตำแหน่งใน sel
        self.energy = 0.0
        self.runs = 0
        self.value = 0.0

    # ---- ค่าเป้าหมาย
    def npv_of(self, n: int, energy: float, runs: int) -> float:
        return npv(n, energy, self.prm, runs)

    def run_change_add(self, j: int) -> int:
        """ΔR ถ้าเพิ่มแผง j (ตอนนี้ j ยังไม่ได้วาง)"""
        lj, rj = self.left[j], self.right[j]
        return 1 - int(lj >= 0 and self.placed[lj]) - int(rj >= 0 and self.placed[rj])

    def is_free(self, j: int, ignore: int = -1) -> bool:
        """ตำแหน่ง j ว่างทั้งหมดไหม (นับช่องของแผง ignore เป็นช่องว่าง)"""
        p = self.cands[j]
        blk = self.owner[p.r:p.r2, p.c:p.c2]
        return bool(((blk < 0) | (blk == ignore)).all())

    # ---- เปลี่ยนคำตอบจริง
    def add(self, j: int) -> None:
        self.runs += self.run_change_add(j)
        p = self.cands[j]
        self.owner[p.r:p.r2, p.c:p.c2] = j
        self.placed[j] = True
        self.pos[j] = len(self.sel)
        self.sel.append(j)
        self.energy += p.energy

    def remove(self, i: int) -> None:
        p = self.cands[i]
        self.owner[p.r:p.r2, p.c:p.c2] = -1
        self.placed[i] = False
        k = self.pos.pop(i)                     # สลับตัวท้ายมาแทน -> ลบได้ O(1)
        last = self.sel.pop()
        if last != i:
            self.sel[k] = last
            self.pos[last] = k
        self.energy -= p.energy
        self.runs -= self.run_change_add(i)     # i ถูกเอาออกแล้ว -> ΔR ของการใส่กลับ = ส่วนที่ลดไป

    def walkway_ok(self) -> bool:
        reach = self.checker.reachable(self.owner >= 0)
        has = self.checker.panel_has_access
        return all(has(self.cands[i], reach) for i in self.sel)

    def panels(self) -> list[Panel]:
        return [self.cands[i] for i in sorted(self.sel)]


# =============================================================================
# solve
# =============================================================================
def solve(roof: np.ndarray, cands: list[Panel], conflicts: list[set[int]], prm: EconParams,
          seed: int = 0, params: SAParams | None = None, checker: WalkwayChecker | None = None,
          init_panels: list[Panel] | None = None) -> SolveResult:
    """
    conflicts   : conflicts[i] = แผงที่ทับกับแผง i (ใช้เป็น "เพื่อนบ้าน" ของ move แบบ shift)
    seed        : seed ของการสุ่ม
    params      : SAParams (ไม่ใส่ = ค่าตามขนาดหลังคา)
    init_panels : คำตอบเริ่มต้น (ไม่ใส่ + init="greedy" -> รัน Greedy ให้)
    """
    t0 = time.perf_counter()
    params = params or default_params(max(roof.shape))
    checker = checker or WalkwayChecker(roof)
    rng = np.random.default_rng(seed)
    nc = len(cands)
    nbrs = [np.fromiter(conflicts[i], dtype=np.int64) for i in range(nc)]
    st = _State(roof, cands, prm, checker)
    if nc == 0:
        return SolveResult(time_s=time.perf_counter() - t0, status="no candidates")

    # ---- คำตอบเริ่มต้น
    if init_panels is None and params.init == "greedy":
        from solvers import greedy
        init_panels = greedy.solve(roof, cands, conflicts, prm, checker=checker).panels
    index = {(p.r, p.c, p.h, p.w): i for i, p in enumerate(cands)}
    for p in init_panels or []:
        st.add(index[(p.r, p.c, p.h, p.w)])
    st.value = st.npv_of(len(st.sel), st.energy, st.runs)

    def _random_free(ignore: int) -> int:
        """สุ่มตำแหน่งที่ว่าง (ลองได้ไม่เกิน FREE_TRIES ครั้ง) ไม่เจอคืน -1"""
        for j in rng.integers(nc, size=FREE_TRIES):
            j = int(j)
            if not st.placed[j] and st.is_free(j, ignore=ignore):
                return j
        return -1

    def propose(kind: str):
        """สุ่ม move 1 ครั้ง คืน (ΔNPV, ถอด, ใส่) หรือ None ถ้าทำไม่ได้ (ยังไม่เปลี่ยน state)"""
        n = len(st.sel)
        if kind == "add" or (n == 0 and kind != "add"):
            j = _random_free(-1)
            if j < 0:
                return None
            rem, add = -1, j
        elif kind == "remove":
            rem, add = st.sel[int(rng.integers(n))], -1
        elif kind == "shift":
            i = st.sel[int(rng.integers(n))]
            if len(nbrs[i]) == 0:
                return None
            j = int(nbrs[i][rng.integers(len(nbrs[i]))])
            if not st.is_free(j, ignore=i):
                return None
            rem, add = i, j
        else:                                        # relocate
            i = st.sel[int(rng.integers(n))]
            j = _random_free(i)
            if j < 0:
                return None
            rem, add = i, j
        # ΔNPV: ถอดก่อนแล้วใส่ (คิดจำนวนแถวรางตามลำดับนี้)
        n2, e2, r2 = n, st.energy, st.runs
        if rem >= 0:
            st.placed[rem] = False
            r2 -= st.run_change_add(rem)
            st.placed[rem] = True
            n2 -= 1
            e2 -= cands[rem].energy
        if add >= 0:
            if rem >= 0:
                st.placed[rem] = False
            r2 += st.run_change_add(add)
            if rem >= 0:
                st.placed[rem] = True
            n2 += 1
            e2 += cands[add].energy
        return st.npv_of(n2, e2, r2) - st.value, rem, add

    def apply(rem: int, add: int) -> bool:
        """ทำ move จริง ถ้าทางเดินขาด -> ย้อนกลับแล้วคืน False"""
        if rem >= 0:
            st.remove(rem)
        if add >= 0:
            st.add(add)
            if not st.walkway_ok():                  # การถอดอย่างเดียวไม่ทำให้ทางเดินขาด
                st.remove(add)
                if rem >= 0:
                    st.add(rem)
                return False
        return True

    probs = np.array(params.move_prob, dtype=float)
    probs /= probs.sum()

    # ---- ตั้ง T0 อัตโนมัติจาก move สุ่ม (ไม่เปลี่ยนคำตอบ)
    worse = []
    for _ in range(400):
        mv = propose(MOVES[rng.choice(4, p=probs)])
        if mv is not None and mv[0] < 0:
            worse.append(-mv[0])
    t_start = (float(np.mean(worse)) if worse else 1000.0) / -math.log(params.p0)
    alpha = params.t_end_ratio ** (1.0 / max(1, params.max_iter))

    best_val = st.value
    best_sel = list(st.sel)
    history = [(0, 0.0, st.value, best_val)]
    stats = {k: [0, 0] for k in MOVES}               # move -> [ลอง, รับ]
    temp = t_start
    kinds = rng.choice(4, size=params.max_iter, p=probs)
    rand = rng.random(params.max_iter)

    for it in range(params.max_iter):
        kind = MOVES[kinds[it]]
        stats[kind][0] += 1
        mv = propose(kind)
        if mv is not None:
            delta, rem, add = mv
            if (delta >= 0 or rand[it] < math.exp(delta / temp)) and apply(rem, add):
                st.value += delta
                stats[kind][1] += 1
                if st.value > best_val + 1e-9:
                    best_val = st.value
                    best_sel = list(st.sel)
        temp *= alpha
        if (it + 1) % params.log_every == 0:
            history.append((it + 1, time.perf_counter() - t0, st.value, best_val))

    best = sorted(best_sel)
    panels = [cands[i] for i in best]
    energy = sum(p.energy for p in panels)
    return SolveResult(
        panels=panels,
        objective=best_val,
        energy=energy,
        time_s=time.perf_counter() - t0,
        status=f"T0={t_start:,.0f} accept=" + ",".join(f"{k}:{a}/{t}" for k, (t, a) in stats.items()),
        curve=history,                               # [(รอบ, เวลา, NPV ปัจจุบัน, NPV ดีที่สุด)]
    )


# =============================================================================
# Test — รันด้วย: python3 -m solvers.sa
# =============================================================================
if __name__ == "__main__":
    from candidates import generate_candidates
    from conflict import build_conflicts
    from economics import PARAMS
    from evaluate import count_runs, is_feasible, objective
    from rooftop import ROOF_TYPES, generate_instance, make_rect_roof
    from solvers import greedy

    # Test 1: ΔNPV ที่คำนวณระหว่างทางต้องตรงกับ NPV ที่คิดใหม่ทั้งหมด และคำตอบผ่านการตรวจ
    roof = make_rect_roof(14)
    cands = generate_candidates(roof)
    conf = build_conflicts(cands)
    res = solve(roof, cands, conf, PARAMS[20], seed=1, params=SAParams(max_iter=5000, init="empty"))
    ok, why = is_feasible(res.panels, roof)
    assert ok, why
    assert abs(res.objective - objective(res.panels, PARAMS[20])) < 1e-3, (res.objective, objective(res.panels, PARAMS[20]))
    print(f"Test 1 ผ่าน: เริ่มจากหลังคาว่าง 14x14 -> {len(res.panels)} แผง NPV {res.objective:,.0f} (ตรงกับคิดใหม่)")

    # Test 2: seed เดิม -> ผลเดิม
    res2 = solve(roof, cands, conf, PARAMS[20], seed=1, params=SAParams(max_iter=5000, init="empty"))
    assert res2.panels == res.panels
    print("Test 2 ผ่าน: seed เดิมได้ผลเดิม")

    # Test 3: หลังคาทดลอง -> เริ่มจาก Greedy แล้วต้องไม่แย่กว่า Greedy และผ่านการตรวจ
    print("\nSA (seed 1) บนหลังคาทดลอง:")
    for code, (shape, n) in ROOF_TYPES.items():
        roof, seed = generate_instance(code, 1)
        cands = generate_candidates(roof)
        conf = build_conflicts(cands)
        g = greedy.solve(roof, cands, conf, PARAMS[n])
        r = solve(roof, cands, conf, PARAMS[n], seed=1)
        ok, why = is_feasible(r.panels, roof)
        assert ok, why
        assert abs(r.objective - objective(r.panels, PARAMS[n])) < 1e-3
        assert r.objective >= g.objective - 1e-6
        print(f"  {shape}{n} seed {seed}: Greedy {len(g.panels):3d} แผง NPV {g.objective:11,.0f} -> "
              f"SA {len(r.panels):3d} แผง {count_runs(r.panels):3d} แถวราง NPV {r.objective:11,.0f} "
              f"(+{100 * (r.objective - g.objective) / g.objective:.2f}%) | {r.time_s:.1f} s")
        print(f"      {r.status}")
    print("Test 3 ผ่าน: SA ไม่แย่กว่า Greedy และผ่านการตรวจทุกหลัง")
