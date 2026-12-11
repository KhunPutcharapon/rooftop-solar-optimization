"""
solvers/ga.py — Genetic Algorithm: ค้นหาด้วย "ประชากร" ของคำตอบ ผสมคำตอบดี ๆ เข้าด้วยกันแล้วกลายพันธุ์

มี 2 แบบ (default_params(size, local=...))
    GA     : GA ล้วน
    GA+LS  : GA + local search ทุกลูก (memetic / hybrid GA) — ดูผลการตั้งค่าใน default_params

คำตอบ (individual) = ชุดของ candidate ที่เลือกวาง (ไม่ทับกัน ทุกแผงเดินถึงได้)
ใช้ move และตัวช่วยคำนวณชุดเดียวกับ SA / Tabu (solvers/sa.py)

1 รุ่น (generation)
    1. elitism   : เก็บคำตอบที่ดีที่สุด n_elite ตัวไปรุ่นถัดไปเลย
    2. selection : เลือกพ่อแม่ด้วย tournament (สุ่ม k ตัว เอาตัวที่ NPV สูงสุด)
    3. crossover : สุ่มเส้นแบ่งหลังคา (แนวนอนหรือแนวตั้ง)
                   ลูก = แผงของพ่อที่อยู่ฝั่งหนึ่งทั้งแผง + แผงของแม่ที่อยู่อีกฝั่งทั้งแผง
                   แผงที่คร่อมเส้น: ลองใส่ของพ่อหรือแม่ (สุ่มลำดับ) ถ้าไม่ทับแผงที่มีแล้ว
    4. repair    : ถอดแผงที่ทางเดินขาด (ทำซ้ำจนผ่าน — การถอดไม่ทำให้แผงอื่นขาดเพิ่ม)
                   แล้ว "เติม" ที่ว่าง: สุ่มตำแหน่งว่าง fill_tries ครั้ง ใส่ถ้า NPV เพิ่มและทางเดินไม่ขาด
                   (รอยต่อของการผสมมักมีที่ว่าง / แถวรางขาด)
    5. mutation  : ด้วยความน่าจะเป็น p_mutation ทำ move สุ่ม (add/remove/shift/relocate) 1-n_mut ครั้ง
                   ไม่ดูว่า NPV ดีขึ้นไหม (เพิ่มความหลากหลาย) แต่ต้องไม่ทับกันและทางเดินไม่ขาด
    6. (GA+LS)   : local search — ลอง move สุ่ม local_tries ครั้ง ทำเฉพาะที่ NPV เพิ่ม
    ประชากรเริ่มต้น = คำตอบ Greedy + คำตอบ Greedy ที่ถูกรบกวนด้วย move สุ่ม init_moves ครั้ง

มีความสุ่ม: ใช้ seed (1-30 ในการทดลอง) -> seed เดียวกันได้ผลเดิม

รัน test: python3 -m solvers.ga   (รันจากโฟลเดอร์ rooftop-solar-optimization)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from candidates import Panel
from economics import EconParams
from solvers import SolveResult
from solvers.sa import FREE_TRIES, MOVES, _State
from walkway import WalkwayChecker


@dataclass
class GAParams:
    max_gen: int = 60                 # จำนวนรุ่น
    pop_size: int = 30                # ขนาดประชากร
    n_elite: int = 2                  # คำตอบดีที่สุดที่เก็บไปรุ่นถัดไปเลย
    tournament: int = 3               # ขนาด tournament
    p_crossover: float = 0.9          # ความน่าจะเป็นที่จะผสม (ไม่ผสม = คัดลอกพ่อ)
    p_mutation: float = 0.3           # ความน่าจะเป็นที่ลูกจะกลายพันธุ์
    n_mut: int = 3                    # กลายพันธุ์ได้สูงสุดกี่ move
    fill_tries: int = 40              # repair: สุ่มหาตำแหน่งว่างมาเติมกี่ครั้ง
    init_moves: int = 10              # ประชากรเริ่มต้น: รบกวน Greedy ด้วย move สุ่มกี่ครั้ง
    local_tries: int = 0              # local search หลังสร้างลูก: ลอง move ที่ NPV เพิ่มกี่ครั้ง (0 = GA ล้วน)
    move_prob: tuple[float, float, float, float] = (0.25, 0.20, 0.40, 0.15)   # add/remove/shift/relocate
    init: str = "greedy"              # "greedy" หรือ "empty"


def default_params(size: int, local: bool = False) -> GAParams:
    """ค่าตามขนาดหลังคา ตั้งให้เวลาต่อรอบใกล้เคียง SA / Tabu (~2-3 s บน 20x20, ~6 s บน 40x40)
    local=False : GA ล้วน (crossover + mutation + repair/fill)
    local=True  : GA + local search (memetic / hybrid GA) — ลูกทุกตัวถูกปรับด้วย move ที่ NPV เพิ่ม 100 ครั้ง
    เลือกจากการลองบนหลังคา seed 101/201/301/401 ภายใต้เวลาเท่ากัน:
        GA ล้วน: p_mutation 0.3 / 0.6 / 0.8 -> 0.6 ดีที่สุด แต่บน 40x40 ดีกว่า Greedy แค่ ~0.5-2%
        (การผสมคำตอบตามเส้นแบ่งหลังคามักทำลายแถวรางที่จัดไว้ดี และ repair ต้องถอดแผงตรงรอยต่อ)
        GA + local search 50 / 100 / 200 ครั้ง, ประชากร 20 / 30 -> 100 ครั้ง + ประชากร 20"""
    if not local:
        if size <= 20:
            return GAParams(max_gen=120, pop_size=30, p_mutation=0.6)
        return GAParams(max_gen=150, pop_size=30, p_mutation=0.6, fill_tries=80, init_moves=20, n_mut=5)
    if size <= 20:
        return GAParams(max_gen=50, pop_size=20, p_mutation=0.6, local_tries=100)
    return GAParams(max_gen=80, pop_size=20, p_mutation=0.6, local_tries=100, fill_tries=80, init_moves=20, n_mut=5)


# =============================================================================
# ตัวช่วย: สร้าง / ซ่อม / กลายพันธุ์ คำตอบ (ทำงานบน _State ของ SA)
# =============================================================================
class _Ops:
    def __init__(self, roof, cands, conflicts, prm, checker, rng, params: GAParams):
        self.roof, self.cands, self.prm, self.checker = roof, cands, prm, checker
        self.rng, self.p = rng, params
        self.nc = len(cands)
        self.nbrs = [np.fromiter(conflicts[i], dtype=np.int64) for i in range(self.nc)]
        probs = np.array(params.move_prob, dtype=float)
        self.probs = probs / probs.sum()

    def state(self, sel) -> _State:
        st = _State(self.roof, self.cands, self.prm, self.checker)
        for i in sel:
            st.add(i)
        st.value = st.npv_of(len(st.sel), st.energy, st.runs)
        return st

    def value_after(self, st: _State, rem: int, add: int) -> float:
        n2, e2, r2 = len(st.sel), st.energy, st.runs
        if rem >= 0:
            st.placed[rem] = False
            r2 -= st.run_change_add(rem)
            n2 -= 1
            e2 -= self.cands[rem].energy
        if add >= 0:
            r2 += st.run_change_add(add)
            n2 += 1
            e2 += self.cands[add].energy
        if rem >= 0:
            st.placed[rem] = True
        return st.npv_of(n2, e2, r2)

    def random_free(self, st: _State, ignore: int = -1) -> int:
        for j in self.rng.integers(self.nc, size=FREE_TRIES):
            j = int(j)
            if not st.placed[j] and st.is_free(j, ignore=ignore):
                return j
        return -1

    def try_move(self, st: _State, kind: str, improve_only: bool = False) -> bool:
        """move สุ่ม 1 ครั้ง — ทำได้ถ้าไม่ทับและทางเดินไม่ขาด
        improve_only=False (mutation): ไม่ดู NPV | True (local search): ทำเฉพาะเมื่อ NPV เพิ่ม"""
        n = len(st.sel)
        rng = self.rng
        if kind == "add" or n == 0:
            rem, add = -1, self.random_free(st)
        elif kind == "remove":
            rem, add = st.sel[int(rng.integers(n))], -1
        elif kind == "shift":
            rem = st.sel[int(rng.integers(n))]
            nb = self.nbrs[rem]
            add = int(nb[rng.integers(len(nb))]) if len(nb) else -1
            if add >= 0 and not st.is_free(add, ignore=rem):
                add = -1
            if add < 0:
                return False
        else:
            rem = st.sel[int(rng.integers(n))]
            add = self.random_free(st, ignore=rem)
            if add < 0:
                return False
        if kind == "add" and add < 0:
            return False
        new_val = self.value_after(st, rem, add)
        if improve_only and new_val <= st.value + 1e-9:
            return False
        if rem >= 0:
            st.remove(rem)
        if add >= 0:
            st.add(add)
            if not st.walkway_ok():
                st.remove(add)
                if rem >= 0:
                    st.add(rem)
                return False
        st.value = new_val
        return True

    def mutate(self, st: _State, n_moves: int) -> None:
        for k in self.rng.choice(4, size=n_moves, p=self.probs):
            self.try_move(st, MOVES[k])

    def local_search(self, st: _State, n_tries: int) -> None:
        """ปรับลูกด้วย move สุ่มที่ทำให้ NPV เพิ่มเท่านั้น (hill climbing สั้น ๆ)"""
        for k in self.rng.choice(4, size=n_tries, p=self.probs):
            self.try_move(st, MOVES[k], improve_only=True)

    def repair_walkway(self, st: _State) -> None:
        """ถอดแผงที่ไม่มีทางเดินถึง จนทุกแผงผ่าน"""
        while True:
            reach = self.checker.reachable(st.owner >= 0)
            bad = [i for i in st.sel if not self.checker.panel_has_access(self.cands[i], reach)]
            if not bad:
                break
            for i in bad:
                st.remove(i)
        st.value = st.npv_of(len(st.sel), st.energy, st.runs)

    def fill(self, st: _State) -> None:
        """เติมที่ว่าง: ใส่ตำแหน่งสุ่มที่ทำให้ NPV เพิ่มและทางเดินไม่ขาด"""
        for _ in range(self.p.fill_tries):
            j = self.random_free(st)
            if j < 0:
                break
            new_val = self.value_after(st, -1, j)
            if new_val <= st.value + 1e-9:
                continue
            st.add(j)
            if st.walkway_ok():
                st.value = new_val
            else:
                st.remove(j)

    def crossover(self, a: list[int], b: list[int]) -> _State:
        rows, cols = self.roof.shape
        rng = self.rng
        horizontal = bool(rng.integers(2))
        cut = int(rng.integers(1, rows if horizontal else cols))
        child = _State(self.roof, self.cands, self.prm, self.checker)

        def side(i):            # 0 = ก่อนเส้น, 1 = หลังเส้น, -1 = คร่อม
            p = self.cands[i]
            lo, hi = (p.r, p.r2) if horizontal else (p.c, p.c2)
            return 0 if hi <= cut else (1 if lo >= cut else -1)

        straddle = []
        for i in a:
            s = side(i)
            if s == 0:
                child.add(i)
            elif s == -1:
                straddle.append(i)
        for i in b:
            s = side(i)
            if s == 1 and not child.placed[i] and child.is_free(i):
                child.add(i)
            elif s == -1:
                straddle.append(i)
        rng.shuffle(straddle)
        for i in straddle:
            if not child.placed[i] and child.is_free(i):
                child.add(i)
        self.repair_walkway(child)
        return child


# =============================================================================
# solve
# =============================================================================
def solve(roof: np.ndarray, cands: list[Panel], conflicts: list[set[int]], prm: EconParams,
          seed: int = 0, params: GAParams | None = None, checker: WalkwayChecker | None = None,
          init_panels: list[Panel] | None = None) -> SolveResult:
    """
    conflicts   : conflicts[i] = แผงที่ทับกับแผง i (ใช้ใน move แบบ shift)
    seed        : seed ของการสุ่ม
    params      : GAParams (ไม่ใส่ = ค่าตามขนาดหลังคา)
    init_panels : คำตอบเริ่มต้น (ไม่ใส่ + init="greedy" -> รัน Greedy ให้)
    """
    t0 = time.perf_counter()
    params = params or default_params(max(roof.shape))
    checker = checker or WalkwayChecker(roof)
    rng = np.random.default_rng(seed)
    if not cands:
        return SolveResult(time_s=time.perf_counter() - t0, status="no candidates")
    ops = _Ops(roof, cands, conflicts, prm, checker, rng, params)

    # ---- ประชากรเริ่มต้น
    if init_panels is None and params.init == "greedy":
        from solvers import greedy
        init_panels = greedy.solve(roof, cands, conflicts, prm, checker=checker).panels
    index = {(p.r, p.c, p.h, p.w): i for i, p in enumerate(cands)}
    base = [index[(p.r, p.c, p.h, p.w)] for p in init_panels or []]
    pop: list[tuple[float, list[int]]] = []
    first = ops.state(base)
    pop.append((first.value, list(first.sel)))
    while len(pop) < params.pop_size:
        st = ops.state(base)
        ops.mutate(st, params.init_moves)
        ops.fill(st)
        pop.append((st.value, list(st.sel)))

    best_val, best_sel = max(pop, key=lambda t: t[0])
    best_sel = list(best_sel)
    history = [(0, time.perf_counter() - t0, float(np.mean([v for v, _ in pop])), best_val)]

    def pick() -> list[int]:
        idx = rng.choice(len(pop), size=params.tournament, replace=False)
        return pop[max(idx, key=lambda k: pop[k][0])][1]

    for gen in range(1, params.max_gen + 1):
        pop.sort(key=lambda t: -t[0])
        nxt = [(v, list(s)) for v, s in pop[:params.n_elite]]
        while len(nxt) < params.pop_size:
            a = pick()
            if rng.random() < params.p_crossover:
                child = ops.crossover(a, pick())
            else:
                child = ops.state(a)
            if rng.random() < params.p_mutation:
                ops.mutate(child, int(rng.integers(1, params.n_mut + 1)))
            ops.fill(child)
            if params.local_tries:
                ops.local_search(child, params.local_tries)
            nxt.append((child.value, list(child.sel)))
        pop = nxt
        gen_best = max(pop, key=lambda t: t[0])
        if gen_best[0] > best_val + 1e-9:
            best_val, best_sel = gen_best[0], list(gen_best[1])
        history.append((gen, time.perf_counter() - t0, float(np.mean([v for v, _ in pop])), best_val))

    panels = [cands[i] for i in sorted(best_sel)]
    return SolveResult(
        panels=panels,
        objective=best_val,
        energy=sum(p.energy for p in panels),
        time_s=time.perf_counter() - t0,
        status=f"generations={params.max_gen} pop={params.pop_size}",
        curve=history,                       # [(รุ่น, เวลา, NPV เฉลี่ยของประชากร, NPV ดีที่สุด)]
    )


# =============================================================================
# Test — รันด้วย: python3 -m solvers.ga
# =============================================================================
if __name__ == "__main__":
    import sys

    from candidates import generate_candidates
    from conflict import build_conflicts
    from economics import PARAMS
    from evaluate import count_runs, is_feasible, objective
    from rooftop import ROOF_TYPES, generate_instance, make_rect_roof
    from solvers import greedy

    # Test 1: NPV ที่ GA จำไว้ต้องตรงกับคิดใหม่ทั้งหมด และคำตอบผ่านการตรวจ
    roof = make_rect_roof(14)
    cands = generate_candidates(roof)
    conf = build_conflicts(cands)
    res = solve(roof, cands, conf, PARAMS[20], seed=1, params=GAParams(max_gen=15, init="empty", init_moves=30))
    ok, why = is_feasible(res.panels, roof)
    assert ok, why
    assert abs(res.objective - objective(res.panels, PARAMS[20])) < 1e-3
    print(f"Test 1 ผ่าน: เริ่มจากหลังคาว่าง 14x14 -> {len(res.panels)} แผง NPV {res.objective:,.0f} (ตรงกับคิดใหม่)")

    # Test 2: seed เดิม -> ผลเดิม
    res2 = solve(roof, cands, conf, PARAMS[20], seed=1, params=GAParams(max_gen=15, init="empty", init_moves=30))
    assert res2.panels == res.panels
    print("Test 2 ผ่าน: seed เดิมได้ผลเดิม")

    # Test 3: crossover + repair ได้คำตอบที่ผ่านการตรวจเสมอ
    roof, _ = generate_instance(2, 1)
    cands = generate_candidates(roof)
    conf = build_conflicts(cands)
    chk = WalkwayChecker(roof)
    g = greedy.solve(roof, cands, conf, PARAMS[20], checker=chk)
    ops = _Ops(roof, cands, conf, PARAMS[20], chk, np.random.default_rng(0), GAParams())
    index = {(p.r, p.c, p.h, p.w): i for i, p in enumerate(cands)}
    base = [index[(p.r, p.c, p.h, p.w)] for p in g.panels]
    for _ in range(200):
        a, b = ops.state(base), ops.state(base)
        ops.mutate(a, 15)
        ops.mutate(b, 15)
        child = ops.crossover(list(a.sel), list(b.sel))
        ops.fill(child)
        panels = [cands[i] for i in child.sel]
        ok, why = is_feasible(panels, roof)
        assert ok, why
        assert abs(child.value - objective(panels, PARAMS[20])) < 1e-3
    print("Test 3 ผ่าน: crossover + repair + fill 200 ครั้ง ผ่านการตรวจและ NPV ตรงทุกครั้ง")

    # Test 4: หลังคาทดลอง -> ไม่แย่กว่า Greedy และผ่านการตรวจ   (ข้ามได้ด้วย --quick)
    if "--quick" not in sys.argv:
        print("\nGA (seed 1) บนหลังคาทดลอง:")
        for code, (shape, n) in ROOF_TYPES.items():
            roof, seed = generate_instance(code, 1)
            cands = generate_candidates(roof)
            conf = build_conflicts(cands)
            g = greedy.solve(roof, cands, conf, PARAMS[n])
            for local in (False, True):
                r = solve(roof, cands, conf, PARAMS[n], seed=1, params=default_params(n, local))
                ok, why = is_feasible(r.panels, roof)
                assert ok, why
                assert abs(r.objective - objective(r.panels, PARAMS[n])) < 1e-3
                assert r.objective >= g.objective - 1e-6
                print(f"  {shape}{n} seed {seed}: Greedy {g.objective:11,.0f} -> {'GA+LS' if local else 'GA   '} "
                      f"{len(r.panels):3d} แผง {count_runs(r.panels):3d} แถวราง NPV {r.objective:11,.0f} "
                      f"(+{100 * (r.objective - g.objective) / g.objective:.2f}%) | {r.time_s:.1f} s")
        print("Test 4 ผ่าน: GA ไม่แย่กว่า Greedy และผ่านการตรวจทุกหลัง")
