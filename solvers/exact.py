"""
solvers/exact.py — Exact baseline: MILP ที่หาคำตอบ NPV สูงสุดจริง (ใช้กับหลังคา 20x20)

ตัวแปร
    x_i ∈ {0,1}      วาง candidate i หรือไม่
    S, B  >= 0       ไฟที่ใช้เอง / ขายคืนต่อปี
    u_k ∈ {0,1}      ใช้ inverter ขนาด k (3/5/10/12/15 kW),   m ∈ Z+ = จำนวน inverter 20 kW
    y_c ∈ {0,1}      ช่อง c เดินไปถึงได้จากทางขึ้นหลังคาหรือไม่
    f_uv >= 0        flow ที่ไหลจากช่อง u ไปช่อง v (ใช้พิสูจน์ว่าเดินถึงได้จริง)

เป้าหมาย  max  a_self·S + a_exp·B − 11,000·n − (Σ ราคา_k·u_k + 78,000·m) − 2,300·Σ start_i
          n = Σ x_i,  a_self / a_exp = ราคาไฟ x ผลรวมตัวคูณส่วนลด 25 ปี / 10 ปี

เงื่อนไข
    (1) ห้ามทับ          Σ_{i ครอบช่อง c} x_i <= 1                       ทุกช่อง c
    (2) NPV แบบ min      S <= E,  S <= L,  S + B <= E,  B <= B_max,     E = Σ e_i·x_i
        (เป้าหมายให้ราคา S สูงกว่า B จึงได้ S = min(E, L) และ B = min(E − L, B_max) เอง)
    (3) inverter เป็นขั้น 0.55·n <= Σ ขนาด_k·u_k + 20·m,  Σ u_k + [m > 0] <= 1
    (3.1) แถวราง       start_i >= x_i − x_{แผงชิดซ้ายของ i}   (start_i = 1 -> i เป็นหัวแถวราง)
    (4) ทางเดิน (flow)
        - ช่องที่มีแผงทับเดินไม่ได้           y_c + Σ_{i ครอบ c} x_i <= 1
        - ทางขึ้นหลังคาปล่อย flow ได้ ช่องที่ y_c = 1 ต้อง "รับ" flow 1 หน่วย:
              flow เข้า − flow ออก (+ flow จากทางขึ้น ถ้าเป็นทางขึ้น) = y_c
        - flow ไหลผ่านได้เฉพาะช่องที่ y = 1:  f_uv <= N·y_u,  f_uv <= N·y_v
          -> ช่องที่ y = 1 ได้ ต้องมีเส้นทางช่อง y = 1 ต่อกันไปถึงทางขึ้นจริง
        - ทุกแผงที่วางต้องมีช่องข้างแผงที่เดินถึงได้   x_i <= Σ_{c ข้างแผง i} y_c

โมเดลเขียนครั้งเดียวใน LinearModel แล้วส่งให้ solver ได้ 2 ตัว
    backend="cpsat" : OR-Tools CP-SAT (ตาม proposal)
    backend="highs" : scipy.optimize.milp (HiGHS) ใช้ตรวจสมการ / สำรองเมื่อไม่มี OR-Tools

รัน test: python -m solvers.exact   (รันจากโฟลเดอร์ rooftop-solar-optimization)
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from candidates import Panel
from economics import EconParams, _annuity, npv
from solvers import SolveResult
from walkway import WalkwayChecker

E_SCALE = 24          # ไฟเก็บเป็นหน่วย 1/24 kWh -> ทุกค่าเป็นจำนวนเต็มพอดี (811.25 x 24 = 19,470)
OBJ_SCALE = 100       # CP-SAT ต้องการสัมประสิทธิ์เป็นจำนวนเต็ม -> คูณ 100 (ละเอียด 0.01 บาท)
_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


# =============================================================================
# 1) LinearModel — เก็บโมเดลแบบกลาง ๆ แล้วแปลงไปให้ solver แต่ละตัว
# =============================================================================
class LinearModel:
    def __init__(self):
        self.lb: list[float] = []
        self.ub: list[float] = []
        self.integer: list[bool] = []
        self.names: list[str] = []
        self.rows: list[tuple[dict[int, float], float, float]] = []   # (สัมประสิทธิ์, lb, ub)
        self.obj: dict[int, float] = {}
        self.obj_const = 0.0

    def var(self, name: str, lb: float, ub: float, integer: bool = True) -> int:
        self.lb.append(lb)
        self.ub.append(ub)
        self.integer.append(integer)
        self.names.append(name)
        return len(self.lb) - 1

    def con(self, coeffs: dict[int, float], lb: float = -np.inf, ub: float = np.inf) -> None:
        self.rows.append((coeffs, lb, ub))

    # -------------------------------------------------------------------------
    def solve_cpsat(self, time_limit: float, seed: int, workers: int,
                    hint: dict[int, int] | None = None):
        from ortools.sat.python import cp_model

        m = cp_model.CpModel()
        v = [m.NewIntVar(int(lo), int(hi), n) for lo, hi, n in zip(self.lb, self.ub, self.names)]
        for coeffs, lo, hi in self.rows:
            expr = sum(int(round(c)) * v[i] for i, c in coeffs.items())
            m.AddLinearConstraint(expr, int(lo) if lo > -np.inf else cp_model.INT_MIN,
                                  int(hi) if hi < np.inf else cp_model.INT_MAX)
        m.Maximize(sum(int(round(c * OBJ_SCALE)) * v[i] for i, c in self.obj.items()))
        for i, val in (hint or {}).items():
            m.AddHint(v[i], val)
        s = cp_model.CpSolver()
        s.parameters.max_time_in_seconds = time_limit
        s.parameters.random_seed = seed
        s.parameters.num_workers = workers
        st = s.Solve(m)
        if st not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None, False, None, s.StatusName(st)
        vals = [s.Value(x) for x in v]
        bound = s.BestObjectiveBound() / OBJ_SCALE + self.obj_const
        return vals, st == cp_model.OPTIMAL, bound, s.StatusName(st)

    # -------------------------------------------------------------------------
    def solve_highs(self, time_limit: float):
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix

        nv = len(self.lb)
        r, c, d, lo, hi = [], [], [], [], []
        for k, (coeffs, a, b) in enumerate(self.rows):
            for i, val in coeffs.items():
                r.append(k)
                c.append(i)
                d.append(val)
            lo.append(a)
            hi.append(b)
        A = coo_matrix((d, (r, c)), shape=(len(self.rows), nv)).tocsr()
        cost = np.zeros(nv)
        for i, val in self.obj.items():
            cost[i] = -val                                  # milp หาค่าต่ำสุด -> ใส่ลบ
        res = milp(cost, constraints=[LinearConstraint(A, lo, hi)],
                   integrality=np.array(self.integer, dtype=int),
                   bounds=Bounds(self.lb, self.ub),
                   options={"time_limit": time_limit, "disp": False})
        if res.x is None:
            return None, False, None, res.message
        vals = [int(round(x)) for x in res.x]
        bound = None
        if getattr(res, "mip_dual_bound", None) is not None:
            bound = -res.mip_dual_bound + self.obj_const
        return vals, res.status == 0, bound, res.message


# =============================================================================
# 2) build_model — สร้างโมเดล MILP ของหลังคา 1 หลัง
# =============================================================================
def build_model(roof: np.ndarray, cands: list[Panel], prm: EconParams):
    lm = LinearModel()
    nc = len(cands)
    max_n = nc

    # ---- ตัวแปรแผง x_i
    x = [lm.var(f"x{i}", 0, 1) for i in range(nc)]
    e_units = [int(round(p.energy * E_SCALE)) for p in cands]

    # (1) ห้ามทับ: รวมแผงที่ครอบช่องเดียวกัน
    covers: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, p in enumerate(cands):
        for cell in p.cells():
            covers[cell].append(i)
    for members in covers.values():
        if len(members) > 1:
            lm.con({x[i]: 1 for i in members}, ub=1)

    # (2) ไฟใช้เอง S และขายคืน B
    L = int(round(prm.load_kwh * E_SCALE))
    bmax = int(round(prm.export_cap_kwh * E_SCALE))
    e_max = sum(e_units)
    S = lm.var("S", 0, min(L, e_max))
    B = lm.var("B", 0, min(bmax, e_max))
    lm.con({S: 1, **{x[i]: -e for i, e in enumerate(e_units)}}, ub=0)          # S <= E
    lm.con({S: 1, B: 1, **{x[i]: -e for i, e in enumerate(e_units)}}, ub=0)    # S + B <= E

    # (3) inverter เป็นขั้น (หน่วย 0.01 kW: แผง 1 แผง = 55)
    #     เลือก inverter ได้ 1 ขนาด (u_k) หรือใช้ขนาดใหญ่สุดหลายตัว (m ตัว)
    caps = [(int(round(cap * 100)), price) for cap, price in prm.inverter_steps]
    *small, (c_big, p_big) = caps
    u = [lm.var(f"u{c}", 0, 1) for c, _ in small]
    u_big = lm.var("u_big", 0, 1)
    m_big = lm.var("m_big", 0, max(1, -(-55 * max_n // c_big)))
    lm.con({**{v: 1 for v in u}, u_big: 1}, ub=1)
    lm.con({m_big: 1, u_big: -lm.ub[m_big]}, ub=0)                            # m > 0 -> u_big = 1
    lm.con({**{x[i]: 55 for i in range(nc)}, **{v: -c for v, (c, _) in zip(u, small)},
            m_big: -c_big}, ub=0)

    # (3.1) แถวราง: start_i = 1 ถ้าวางแผง i แต่ไม่มีแผงแนวเดียวกันชิดซ้าย (แผง i เป็นหัวแถวราง)
    #       start_i >= x_i − x_left(i)  และเป้าหมายหักค่าแถวรางต่อ start_i -> solver ตั้ง start_i ต่ำสุดเอง
    index = {(p.r, p.c, p.h, p.w): i for i, p in enumerate(cands)}
    starts = []
    for i, p in enumerate(cands):
        st = lm.var(f"start{i}", 0, 1, integer=False)
        j = index.get((p.r, p.c - p.w, p.h, p.w))
        lm.con({st: 1, x[i]: -1, **({x[j]: 1} if j is not None else {})}, lb=0)
        starts.append(st)

    # (2.1) ตัดคำตอบที่ผลิตไฟเกินจำเป็น (valid cut ช่วยให้ขอบบนแน่นขึ้น):
    #       ถ้า E > L + B_max + ไฟของแผงที่มากที่สุด จะถอดแผงไหนออกก็ได้โดยรายได้ไม่ลด
    #       แต่ประหยัดค่าแผง (11,000) มากกว่าค่าแถวรางที่อาจเพิ่ม (2,300) -> คำตอบที่ดีที่สุดไม่เกินนี้เสมอ
    lm.con({x[i]: e for i, e in enumerate(e_units)}, ub=L + bmax + max(e_units, default=0))

    # (4) ทางเดิน (แบบย่อ)
    #   ช่องที่ "เดินถึงแน่นอน" = ช่องที่ไม่มี candidate ไหนทับได้ และต่อกับทางขึ้นผ่านช่องแบบเดียวกัน
    #   (เช่น ระยะร่นรอบหลังคา) -> ไม่ต้องมีตัวแปร y ถือว่า y = 1 และใช้เป็นทางขึ้นของ flow
    #   ตัวแปร y และ flow จึงเหลือเฉพาะช่องที่อาจถูกแผงทับ หรือที่ยังไม่แน่ว่าเดินถึง
    wc = WalkwayChecker(roof)
    rows, cols = roof.shape
    walk = {tuple(map(int, rc)) for rc in np.argwhere(wc.walkable)}
    never = {c for c in walk if not covers.get(c)}
    sure: set[tuple[int, int]] = {c for c in never if wc.sources[c]}
    stack = list(sure)
    while stack:
        r, c = stack.pop()
        for dr, dc in _STEPS:
            nb = (r + dr, c + dc)
            if nb in never and nb not in sure:
                sure.add(nb)
                stack.append(nb)

    cells = sorted(walk - sure)
    big_n = max(1, len(cells))
    y = {cell: lm.var(f"y{cell}", 0, 1) for cell in cells}
    for cell in cells:                                     # ช่องที่มีแผงทับเดินไม่ได้
        if covers.get(cell):
            lm.con({y[cell]: 1, **{x[i]: 1 for i in covers[cell]}}, ub=1)
    inflow: dict[tuple[int, int], dict[int, float]] = {cell: {} for cell in cells}
    for (r, c) in cells:
        entry = wc.sources[r, c]                           # ทางขึ้นเอง หรือติดช่องที่เดินถึงแน่นอน
        for dr, dc in _STEPS:
            nb = (r + dr, c + dc)
            if nb in y:
                f = lm.var(f"f{(r, c)}{nb}", 0, big_n, integer=False)
                lm.con({f: 1, y[(r, c)]: -big_n}, ub=0)
                lm.con({f: 1, y[nb]: -big_n}, ub=0)
                inflow[nb][f] = inflow[nb].get(f, 0) + 1
                inflow[(r, c)][f] = inflow[(r, c)].get(f, 0) - 1
            elif nb in sure:
                entry = True
        if entry:
            g = lm.var(f"g{(r, c)}", 0, big_n, integer=False)
            lm.con({g: 1, y[(r, c)]: -big_n}, ub=0)
            inflow[(r, c)][g] = 1
    for cell in cells:                                     # flow เข้า − ออก = y
        lm.con({**inflow[cell], y[cell]: -1}, lb=0, ub=0)
    for i, p in enumerate(cands):                          # ทุกแผงต้องมีช่องข้าง ๆ ที่เดินถึง
        border = [(p.r - 1, j) for j in range(p.c, p.c2)] + [(p.r2, j) for j in range(p.c, p.c2)] \
            + [(k, p.c - 1) for k in range(p.r, p.r2)] + [(k, p.c2) for k in range(p.r, p.r2)]
        if any(b in sure for b in border):                 # ติดช่องที่เดินถึงแน่นอน -> ผ่านเสมอ
            continue
        nbrs = [y[b] for b in border if b in y]
        lm.con({x[i]: 1, **{v: -1 for v in nbrs}}, ub=0)

    # ---- เป้าหมาย
    a_self = prm.price_self * _annuity(prm.discount, prm.years) / E_SCALE
    a_exp = prm.price_export * _annuity(prm.discount, min(prm.export_years, prm.years)) / E_SCALE
    lm.obj = {S: a_self, B: a_exp, m_big: -p_big, **{v: -p for v, (_, p) in zip(u, small)},
              **{x[i]: -prm.cost_panel for i in range(nc)},
              **{st: -prm.cost_run for st in starts}}
    return lm, x, y


# =============================================================================
# 2.2) prune_candidates — ตัดแผงที่ไม่มีทางอยู่ในคำตอบที่ดีที่สุด
# =============================================================================
def prune_candidates(cands: list[Panel], prm: EconParams) -> list[Panel]:
    """แผงที่ผลิตไฟน้อยจน "รายได้สูงสุดที่ทำได้ + ค่าแถวรางที่อาจประหยัด < ค่าแผง"
    ถอดออกจากคำตอบไหนก็ได้ NPV สูงขึ้นเสมอ (ทางเดินก็ไม่ขาด เพราะช่องว่างเพิ่ม)
    -> ตัดทิ้งก่อนสร้างโมเดล  (เช่น แผงที่ 5 จาก 6 แถบโดนเงา ผลิตแค่ 1/6)"""
    best_rate = max(prm.price_self * _annuity(prm.discount, prm.years),
                    prm.price_export * _annuity(prm.discount, min(prm.export_years, prm.years)))
    return [p for p in cands if p.energy * best_rate + prm.cost_run >= prm.cost_panel]


# =============================================================================
# 3) solve
# =============================================================================
def solve(roof: np.ndarray, cands: list[Panel], prm: EconParams, time_limit: float = 300.0,
          backend: str = "cpsat", seed: int = 0, workers: int = 8,
          warm_start: list[Panel] | None = None) -> SolveResult:
    """หาคำตอบ NPV สูงสุด
    backend    : "cpsat" (OR-Tools) หรือ "highs" (scipy)
    warm_start : คำตอบเริ่มต้น (เช่นจาก Greedy) ให้ CP-SAT ใช้เป็น hint"""
    t0 = time.perf_counter()
    cands = prune_candidates(cands, prm)
    lm, x, _ = build_model(roof, cands, prm)
    if backend == "cpsat":
        hint = None
        if warm_start:
            chosen = set(warm_start)
            hint = {x[i]: int(p in chosen) for i, p in enumerate(cands)}
        vals, optimal, bound, status = lm.solve_cpsat(time_limit, seed, workers, hint)
    elif backend == "highs":
        vals, optimal, bound, status = lm.solve_highs(time_limit)
    else:
        raise ValueError(f"ไม่รู้จัก backend {backend!r}")
    elapsed = time.perf_counter() - t0
    if vals is None:
        return SolveResult(time_s=elapsed, status=str(status))

    from evaluate import count_runs
    panels = [cands[i] for i in range(len(cands)) if vals[x[i]] > 0]
    e = sum(p.energy for p in panels)
    return SolveResult(panels=panels, objective=npv(len(panels), e, prm, count_runs(panels)), energy=e,
                       time_s=elapsed, optimal=optimal, bound=bound, status=str(status))


# =============================================================================
# 4) brute_force — ไล่ทุกการจัดวาง (หลังคาเล็กเท่านั้น) ไว้ตรวจว่าโมเดลเขียนถูก
# =============================================================================
def brute_force(roof: np.ndarray, cands: list[Panel], prm: EconParams) -> float:
    """เดินทีละช่องตามแถว แต่ละช่องเลือก "ไม่วาง" หรือ "วางแผงที่มีมุมบนซ้ายตรงนี้"
    ทุกชุดที่ไม่ทับกันถูกนับครั้งเดียว แล้วตรวจทางเดิน + คำนวณ NPV ของแต่ละชุด"""
    by_corner = defaultdict(list)
    for p in cands:
        by_corner[(p.r, p.c)].append(p)
    positions = sorted(by_corner)
    used = np.zeros(roof.shape, dtype=bool)
    wc = WalkwayChecker(roof)
    from evaluate import count_runs
    best = 0.0
    chosen: list[Panel] = []

    def dfs(k: int) -> None:
        nonlocal best
        if k == len(positions):
            if chosen and wc.check(chosen, used)[0]:
                best = max(best, npv(len(chosen), sum(p.energy for p in chosen), prm, count_runs(chosen)))
            return
        dfs(k + 1)
        for p in by_corner[positions[k]]:
            area = used[p.r:p.r2, p.c:p.c2]
            if not area.any():
                area[:] = True
                chosen.append(p)
                dfs(k + 1)
                chosen.pop()
                area[:] = False

    dfs(0)
    return best


# =============================================================================
# Test — รันด้วย: python -m solvers.exact
# =============================================================================
if __name__ == "__main__":
    import sys

    from candidates import generate_candidates
    from conflict import build_conflicts
    from economics import PARAMS
    from evaluate import is_feasible, optimality_gap
    from rooftop import OBSTACLE, ROOF_TYPES, SHADE, generate_instance, make_rect_roof
    from solvers import greedy

    try:
        import ortools  # noqa: F401
        backend = "cpsat"
    except ImportError:
        backend = "highs"
    if len(sys.argv) > 1:
        backend = sys.argv[1]
    print(f"backend = {backend}\n")

    # Test 1: เทียบกับ brute force บนหลังคาเล็ก (มีเงา / สิ่งกีดขวาง / L เล็กให้จุดคุ้มอยู่ตรงกลาง)
    rng = np.random.default_rng(11)
    small = EconParams(load_kwh=2_000.0, price_self=4.84)       # ใช้ไฟน้อย -> วางเต็มไม่คุ้ม
    for t in range(6):
        roof = make_rect_roof(8)
        roof[rng.random(roof.shape) < 0.12] = SHADE
        if t % 2:
            roof[int(rng.integers(2, 6)), int(rng.integers(2, 6))] = OBSTACLE
        cands = generate_candidates(roof)
        for prm in (small, PARAMS[20]):
            res = solve(roof, cands, prm, time_limit=60, backend=backend)
            ok, why = is_feasible(res.panels, roof)
            bf = brute_force(roof, cands, prm)
            assert ok, why
            assert res.optimal and abs(res.objective - bf) < 1.0, (t, res.objective, bf)
        print(f"  หลังคา {t + 1}: candidates {len(cands):3d} | NPV* = {bf:10,.0f} ตรงกับ brute force")
    print("Test 1 ผ่าน: Exact ตรงกับ brute force ทุกกรณี (6 หลังคา x 2 ชุดพารามิเตอร์)")

    # Test 2: ทางเดินต้องมีผล -> หลังคาที่ปูเต็มได้ แต่ทางเดินบังคับให้เว้น
    roof = make_rect_roof(14)
    cands = generate_candidates(roof)
    res = solve(roof, cands, EconParams(load_kwh=1e6, price_self=10.0), time_limit=120, backend=backend)
    assert is_feasible(res.panels, roof)[0] and len(res.panels) < 18
    print(f"Test 2 ผ่าน: หลังคา 14x14 ปูเต็มได้ 18 แผง แต่ทางเดินทำให้วางได้ {len(res.panels)} แผง")

    # Exact เทียบกับ Greedy บนหลังคาทดลอง 20x20
    print("\nExact vs Greedy บนหลังคา 20x20:")
    for code, (shape, n) in ROOF_TYPES.items():
        if n != 20:
            continue
        for idx in (1, 2, 3):
            roof, seed = generate_instance(code, idx)
            cands = generate_candidates(roof)
            gr = greedy.solve(roof, cands, build_conflicts(cands), PARAMS[n])
            ex = solve(roof, cands, PARAMS[n], time_limit=300, backend=backend, warm_start=gr.panels)
            assert is_feasible(ex.panels, roof)[0]
            flag = "optimal" if ex.optimal else "ยังไม่ optimal"
            print(f"  {shape}{n} หลังที่ {idx} (seed {seed}): Exact {len(ex.panels):2d} แผง "
                  f"NPV {ex.objective:9,.0f} ({flag}, {ex.time_s:6.1f} s) | Greedy {len(gr.panels):2d} แผง "
                  f"NPV {gr.objective:9,.0f} gap {optimality_gap(gr.objective, ex.objective):.2f}%")
