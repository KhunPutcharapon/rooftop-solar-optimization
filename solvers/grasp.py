"""
solvers/grasp.py — GRASP (Greedy Randomized Adaptive Search Procedure): สร้างคำตอบใหม่หลายรอบด้วย
                   Greedy แบบสุ่ม แล้วปรับแต่ละคำตอบด้วย local search เก็บคำตอบที่ดีที่สุด (multi-start)

ต่างจาก SA / Tabu / ALNS ที่ต่อยอดจากคำตอบเดียวไปเรื่อย ๆ: GRASP เริ่มใหม่จากหลังคาว่างทุกรอบ
จึงใช้ตอบว่า "แค่ Greedy + ความสุ่ม + local search แล้วรันหลายรอบ" ดีพอหรือไม่

1 รอบ (iteration)
    1. construction: เริ่มจากหลังคาว่าง เติมแผงทีละแผงแบบ Greedy แต่สุ่มจาก RCL (restricted candidate list)
         ΔNPV ของทุกตำแหน่งที่ยังวางได้ คิดแบบเดียวกับ Greedy (รวมค่าแถวรางและขั้น inverter)
         RCL = ตำแหน่งที่ ΔNPV ≥ g_max − α·(g_max − g_min)       (value-based RCL, Resende & Ribeiro)
             α = 0 -> Greedy ปกติ, α = 1 -> สุ่มล้วน   ·  สุ่ม α ใหม่ทุกรอบจาก alphas (reactive แบบง่าย)
         สุ่ม 1 ตำแหน่งจาก RCL ถ้าวางแล้วทางเดินขาด -> ตัดตำแหน่งนั้นทิ้ง แล้วสุ่มใหม่
         เติมต่อแม้ ΔNPV ติดลบ จนเติมแล้ว NPV ไม่ดีขึ้น patience แผงติดกัน หรือไฟเกิน L + เพดานขายคืน
         แล้วตัดแผงท้ายหลังจุด NPV สูงสุดทิ้ง (เหมือน Greedy ที่เลือกจำนวนแผงที่ NPV สูงสุด)
    2. local search: ลอง move สุ่ม (add / remove / shift / relocate ชุดเดียวกับ SA) รับเฉพาะที่ NPV เพิ่ม
         หยุดเมื่อไม่ดีขึ้น ls_patience ครั้งติดกัน (first-improvement hill climbing)
    3. ถ้าดีกว่าคำตอบที่ดีที่สุด -> เก็บไว้
    รอบที่ 0 = คำตอบของ Greedy + local search (ให้ทุกวิธีเริ่มจากจุดเดียวกัน และไม่แย่กว่า Greedy)

มีความสุ่ม: ใช้ seed (1-30 ในการทดลอง) -> seed เดียวกันได้ผลเดิม

อ้างอิง: Feo, T. A., & Resende, M. G. C. (1995). Greedy randomized adaptive search procedures.
         Journal of Global Optimization, 6(2), 109–133.

รัน test: python3 -m solvers.grasp   (รันจากโฟลเดอร์ rooftop-solar-optimization)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from candidates import Panel
from economics import PANEL_KWP, EconParams, inverter_cost, revenue
from solvers import SolveResult
from solvers.alns import ALNSParams
from solvers.alns import _Ops as _ALNSOps
from solvers.ga import GAParams
from solvers.ga import _Ops as _GAOps
from solvers.greedy import _revenue_after
from solvers.sa import MOVES, _State
from walkway import WalkwayChecker


@dataclass
class GRASPParams:
    max_iter: int = 40                       # จำนวนรอบ (1 รอบ = สร้างคำตอบใหม่ 1 ครั้ง + local search)
    alphas: tuple[float, ...] = (0.02, 0.05, 0.1)  # α ของ RCL (สุ่มใช้ 1 ค่าต่อรอบ)
    patience: int = 5                        # construction: หยุดเมื่อ NPV ไม่ดีขึ้นกี่แผงติดกัน
    ls_patience: int = 2000                  # local search: หยุดเมื่อไม่ดีขึ้นกี่ครั้งติดกัน
    ls_max: int = 20000                      # local search: ลองได้มากสุดกี่ครั้งต่อรอบ
    move_prob: tuple[float, float, float, float] = (0.25, 0.20, 0.40, 0.15)   # add/remove/shift/relocate
    init: str = "greedy"                     # รอบที่ 0: "greedy" (Greedy + local search) หรือ "empty"


def default_params(size: int) -> GRASPParams:
    """ค่าตามขนาดหลังคา ตั้งให้เวลาต่อรอบใกล้เคียง SA (seed 1, หลังคาลำดับ 1 ของแต่ละแบบ บนเครื่องเดียวกัน)
    ถ้าเครื่องเร็ว/ช้าต่างไป ปรับจำนวนรอบได้ด้วย --max-iter
    เลือก α จากการลองบนหลังคา seed 101/201/301/401: (0.1, 0.2, 0.3) / (0.05, 0.1, 0.2) / (0.02, 0.05, 0.1) / (0.01, 0.03, 0.05)
        α ใหญ่ -> คำตอบตั้งต้นแย่ลงมาก (แผงกระจาย แถวรางเยอะ) local search ซ่อมไม่ทัน
        α เล็กมาก -> คำตอบแทบเหมือน Greedy ทุกรอบ   ->  ใช้ (0.02, 0.05, 0.1)
    20x20: SA ~2.8 s  -> GRASP 40 รอบ ~2.5-3 s
    40x40: SA ~7.5-9 s -> GRASP 30 รอบ ~5-9 s (สร้างคำตอบ 1 ครั้งต้องวาง ~100 แผง)"""
    if size <= 20:
        return GRASPParams(max_iter=40)
    return GRASPParams(max_iter=30)


# =============================================================================
# construction + local search
# =============================================================================
class _Ops:
    def __init__(self, roof, cands: list[Panel], conflicts, prm: EconParams, checker: WalkwayChecker, rng,
                 params: GRASPParams):
        self.roof, self.cands, self.prm, self.checker, self.rng, self.p = roof, cands, prm, checker, rng, params
        self.nc = len(cands)
        self.energy_of = np.array([p.energy for p in cands])
        self.e_stop = prm.load_kwh + prm.export_cap_kwh
        self.space = _ALNSOps(roof, cands, prm, checker, rng, ALNSParams())        # free_mask
        self.moves = _GAOps(roof, cands, conflicts, prm, checker, rng,
                            GAParams(move_prob=params.move_prob))                  # try_move (move ชุดเดียวกับ SA)

    def construct(self, alpha: float) -> _State:
        """สร้างคำตอบจากหลังคาว่างด้วย Greedy แบบสุ่ม (RCL ตาม α)"""
        prm, rng = self.prm, self.rng
        st = _State(self.roof, self.cands, prm, self.checker)
        left, right = np.array(st.left), np.array(st.right)
        banned = np.zeros(self.nc, dtype=bool)        # วางแล้วทางเดินขาด
        added: list[int] = []
        best_val, best_k = 0.0, 0
        while st.energy < self.e_stop:
            ok = self.space.free_mask(st) & ~banned
            if not ok.any():
                break
            n = len(st.sel)
            d_rev = _revenue_after(st.energy, self.energy_of, prm) - revenue(st.energy, prm)
            d_inv = inverter_cost(PANEL_KWP * (n + 1), prm) - inverter_cost(PANEL_KWP * n, prm)
            has_l = (left >= 0) & st.placed[np.maximum(left, 0)]
            has_r = (right >= 0) & st.placed[np.maximum(right, 0)]
            gain = d_rev - prm.cost_panel - d_inv - prm.cost_run * (1 - has_l.astype(int) - has_r.astype(int))
            placed_one = False
            while ok.any():
                g = gain[ok]
                g_max, g_min = g.max(), g.min()
                rcl = np.flatnonzero(ok & (gain >= g_max - alpha * (g_max - g_min) - 1e-9))
                j = int(rcl[0] if alpha <= 0 else rcl[rng.integers(len(rcl))])   # α = 0: เลือกแบบ Greedy (index น้อยก่อน)
                st.add(j)
                if st.walkway_ok():
                    placed_one = True
                    break
                st.remove(j)
                banned[j] = True
                ok[j] = False
            if not placed_one:
                break
            st.value = st.npv_of(len(st.sel), st.energy, st.runs)
            added.append(j)
            if st.value > best_val + 1e-9:
                best_val, best_k = st.value, len(added)
            elif len(added) - best_k >= self.p.patience:
                break
        for j in reversed(added[best_k:]):            # ตัดแผงท้ายที่ไม่คุ้ม (ถอดไม่ทำให้ทางเดินขาด)
            st.remove(j)
        st.value = st.npv_of(len(st.sel), st.energy, st.runs)
        return st

    def local_search(self, st: _State) -> int:
        """hill climbing: move สุ่มที่ NPV เพิ่มเท่านั้น หยุดเมื่อไม่ดีขึ้น ls_patience ครั้งติดกัน คืนจำนวนครั้งที่ลอง"""
        p = self.p
        probs = self.moves.probs
        fails = tries = 0
        while fails < p.ls_patience and tries < p.ls_max:
            kind = MOVES[int(self.rng.choice(4, p=probs))]
            tries += 1
            if self.moves.try_move(st, kind, improve_only=True):
                fails = 0
            else:
                fails += 1
        return tries


# =============================================================================
# solve
# =============================================================================
def solve(roof: np.ndarray, cands: list[Panel], conflicts: list[set[int]], prm: EconParams,
          seed: int = 0, params: GRASPParams | None = None, checker: WalkwayChecker | None = None,
          init_panels: list[Panel] | None = None) -> SolveResult:
    """
    conflicts   : conflicts[i] = แผงที่ทับกับแผง i (ใช้ใน move แบบ shift ของ local search)
    seed        : seed ของการสุ่ม
    params      : GRASPParams (ไม่ใส่ = ค่าตามขนาดหลังคา)
    init_panels : คำตอบของรอบที่ 0 (ไม่ใส่ + init="greedy" -> รัน Greedy ให้)
    """
    t0 = time.perf_counter()
    params = params or default_params(max(roof.shape))
    checker = checker or WalkwayChecker(roof)
    rng = np.random.default_rng(seed)
    if not cands:
        return SolveResult(time_s=time.perf_counter() - t0, status="no candidates")
    ops = _Ops(roof, cands, conflicts, prm, checker, rng, params)

    best_val, best_sel = 0.0, []                      # หลังคาว่าง NPV = 0
    history = []
    it0_val = None

    # ---- รอบที่ 0: Greedy + local search
    if init_panels is None and params.init == "greedy":
        from solvers import greedy
        init_panels = greedy.solve(roof, cands, conflicts, prm, checker=checker).panels
    if init_panels:
        index = {(p.r, p.c, p.h, p.w): i for i, p in enumerate(cands)}
        st = _State(roof, cands, prm, checker)
        for p in init_panels:
            st.add(index[(p.r, p.c, p.h, p.w)])
        st.value = st.npv_of(len(st.sel), st.energy, st.runs)
        ops.local_search(st)
        it0_val = st.value
        if st.value > best_val + 1e-9:
            best_val, best_sel = st.value, list(st.sel)
    history.append((0, time.perf_counter() - t0, it0_val if it0_val is not None else best_val, best_val))

    # ---- รอบที่ 1..max_iter: construction แบบสุ่ม + local search
    n_best = 0
    cons_vals = []
    for it in range(1, params.max_iter + 1):
        alpha = float(params.alphas[int(rng.integers(len(params.alphas)))])
        st = ops.construct(alpha)
        cons_vals.append(st.value)
        ops.local_search(st)
        if st.value > best_val + 1e-9:
            best_val, best_sel = st.value, list(st.sel)
            n_best += 1
        history.append((it, time.perf_counter() - t0, st.value, best_val))

    panels = [cands[i] for i in sorted(best_sel)]
    return SolveResult(
        panels=panels,
        objective=best_val,
        energy=sum(p.energy for p in panels),
        time_s=time.perf_counter() - t0,
        status=(f"iters={params.max_iter} new-best={n_best} "
                f"construct mean={np.mean(cons_vals) if cons_vals else 0:,.0f}"),
        curve=history,                      # [(รอบ, เวลา, NPV ของคำตอบรอบนั้นหลัง local search, NPV ดีที่สุด)]
    )


# =============================================================================
# Test — รันด้วย: python3 -m solvers.grasp
# =============================================================================
if __name__ == "__main__":
    import sys

    from candidates import generate_candidates
    from conflict import build_conflicts
    from economics import PARAMS
    from evaluate import count_runs, is_feasible, objective
    from rooftop import ROOF_TYPES, generate_instance, make_rect_roof
    from solvers import greedy

    # Test 1: เริ่มจากหลังคาว่าง -> NPV ที่ GRASP จำไว้ต้องตรงกับคิดใหม่ทั้งหมด และคำตอบผ่านการตรวจ
    roof = make_rect_roof(14)
    cands = generate_candidates(roof)
    conf = build_conflicts(cands)
    res = solve(roof, cands, conf, PARAMS[20], seed=1, params=GRASPParams(max_iter=5, init="empty"))
    ok, why = is_feasible(res.panels, roof)
    assert ok, why
    assert abs(res.objective - objective(res.panels, PARAMS[20])) < 1e-3, (res.objective, objective(res.panels, PARAMS[20]))
    print(f"Test 1 ผ่าน: เริ่มจากหลังคาว่าง 14x14 -> {len(res.panels)} แผง NPV {res.objective:,.0f} (ตรงกับคิดใหม่)")

    # Test 2: seed เดิม -> ผลเดิม
    res2 = solve(roof, cands, conf, PARAMS[20], seed=1, params=GRASPParams(max_iter=5, init="empty"))
    assert res2.panels == res.panels
    print("Test 2 ผ่าน: seed เดิมได้ผลเดิม")

    # Test 3: construction ทุก α ได้คำตอบที่ผ่านการตรวจ, NPV และจำนวนแถวรางตรง; α = 0 ได้เท่า Greedy
    roof, _ = generate_instance(2, 1)
    cands = generate_candidates(roof)
    conf = build_conflicts(cands)
    chk = WalkwayChecker(roof)
    g = greedy.solve(roof, cands, conf, PARAMS[20], checker=chk)
    ops = _Ops(roof, cands, conf, PARAMS[20], chk, np.random.default_rng(0), GRASPParams())
    for t in range(60):
        alpha = (0.0, 0.1, 0.3, 1.0)[t % 4]
        st = ops.construct(alpha)
        panels = [cands[i] for i in st.sel]
        ok, why = is_feasible(panels, roof)
        assert ok, why
        assert abs(st.value - objective(panels, PARAMS[20])) < 1e-3
        assert st.runs == count_runs(panels)
        if alpha == 0.0:
            assert abs(st.value - g.objective) < 1e-3, (st.value, g.objective)
        ops.local_search(st)
        panels = [cands[i] for i in st.sel]
        assert is_feasible(panels, roof)[0] and abs(st.value - objective(panels, PARAMS[20])) < 1e-3
    print("Test 3 ผ่าน: construction + local search 60 ครั้ง ผ่านการตรวจ NPV ตรง และ α = 0 ได้เท่า Greedy")

    # Test 4: หลังคาทดลอง -> ไม่แย่กว่า Greedy และผ่านการตรวจ   (ข้ามได้ด้วย --quick)
    if "--quick" not in sys.argv:
        print("\nGRASP (seed 1) บนหลังคาทดลอง:")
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
            print(f"  {shape}{n} seed {seed}: Greedy {g.objective:11,.0f} -> GRASP {len(r.panels):3d} แผง "
                  f"{count_runs(r.panels):3d} แถวราง NPV {r.objective:11,.0f} "
                  f"(+{100 * (r.objective - g.objective) / g.objective:.2f}%) | {r.time_s:.1f} s")
            print(f"      {r.status}")
        print("Test 4 ผ่าน: GRASP ไม่แย่กว่า Greedy และผ่านการตรวจทุกหลัง")
