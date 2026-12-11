"""
solvers/greedy.py — Greedy: วางทีละแผงในตำแหน่งที่ทำให้ NPV เพิ่มมากที่สุด แล้วเลือกจำนวนแผงที่ NPV สูงสุด

ใช้เป็น (1) ตัวเทียบขั้นต่ำ และ (2) คำตอบเริ่มต้นของ SA / Tabu / GA / ALNS

NPV ที่เพิ่มเมื่อวางแผง p เพิ่ม 1 แผง
    ΔNPV(p) = รายได้(E + e_p) − รายได้(E) − ค่าแผง − Δค่า inverter − 2,300 · ΔR(p)
    ΔR(p) = จำนวนแถวรางที่เปลี่ยนไป:
        ไม่มีแผงแนวเดียวกันชิดซ้าย/ขวา -> เริ่มแถวใหม่        ΔR = +1
        มีชิดข้างเดียว                -> ต่อแถวเดิม          ΔR =  0
        มีชิดทั้งสองข้าง               -> เชื่อม 2 แถวเป็น 1  ΔR = −1
    -> แผงที่ "ต่อแถวเดิม" ได้เปรียบแผงที่ต้องเริ่มแถวใหม่ แม้ผลิตไฟเท่ากัน

ขั้นตอน
    1. ทุกรอบ คำนวณ ΔNPV ของทุก candidate ที่ยังวางได้ เลือกตัวที่ ΔNPV สูงสุด
       (เท่ากัน -> แถวบนก่อน ซ้ายก่อน)
    2. ถ้าวางแล้ว "ทุกแผงยังเดินถึงได้" -> วาง แล้วตัดแผงที่ทับกับมันทิ้ง
       ถ้าทางเดินขาด -> ตัด candidate นี้ทิ้ง แล้วลองตัวที่ดีรองลงมา
    3. บันทึก NPV หลังวางแต่ละแผง -> ได้เส้น NPV เทียบจำนวนแผง
    4. วางต่อจนไม่มีแผงเหลือ หรือไฟรวมเกิน L + เพดานขายคืน (เกินนี้ไม่มีรายได้เพิ่ม)
    5. คืนคำตอบ = แผง k แผงแรก โดย k = จำนวนที่ NPV สูงสุด
       (ตัดแผงท้าย ๆ ออกไม่ทำให้ทางเดินขาด เพราะช่องว่างมีแต่เพิ่มขึ้น)

ไม่มีความสุ่ม: รันซ้ำได้ผลเดิมทุกครั้ง

รัน test: python3 -m solvers.greedy   (รันจากโฟลเดอร์ rooftop-solar-optimization)
"""
from __future__ import annotations

import time

import numpy as np

from candidates import Panel
from economics import PANEL_KWP, EconParams, inverter_cost, npv, revenue
from solvers import SolveResult
from walkway import WalkwayChecker


def run_neighbors(cands: list[Panel]) -> tuple[list[int], list[int]]:
    """left[i] / right[i] = index ของ candidate แนวเดียวกันที่ชิดซ้าย / ขวาพอดี (-1 = ไม่มี)"""
    index = {(p.r, p.c, p.h, p.w): i for i, p in enumerate(cands)}
    left = [index.get((p.r, p.c - p.w, p.h, p.w), -1) for p in cands]
    right = [index.get((p.r, p.c + p.w, p.h, p.w), -1) for p in cands]
    return left, right


def solve(roof: np.ndarray, cands: list[Panel], conflicts: list[set[int]], prm: EconParams,
          checker: WalkwayChecker | None = None, max_panels: int | None = None) -> SolveResult:
    """
    roof       : grid หลังคา
    cands      : candidate ทั้งหมดจาก candidates.py
    conflicts  : conflicts[i] = แผงที่ทับกับแผง i (จาก conflict.build_conflicts)
    prm        : พารามิเตอร์เศรษฐศาสตร์ของหลังคาขนาดนี้ (economics.PARAMS[n])
    max_panels : ถ้าใส่ -> วางต่อจนครบเท่านี้ (ไว้วาดเส้น NPV ยาวกว่าจุดหยุดปกติ)
    """
    t0 = time.perf_counter()
    checker = checker or WalkwayChecker(roof)
    nc = len(cands)
    energy_of = np.array([p.energy for p in cands])
    left, right = run_neighbors(cands)
    left = np.array(left)
    right = np.array(right)
    e_stop = prm.load_kwh + prm.export_cap_kwh

    alive = np.ones(nc, dtype=bool)          # ยังวางได้ (ไม่ทับแผงเดิม และยังไม่ถูกตัดทิ้ง)
    placed = np.zeros(nc, dtype=bool)
    occupied = np.zeros(roof.shape, dtype=bool)
    chosen: list[Panel] = []
    energy, runs = 0.0, 0
    curve = [(0, 0.0, 0.0, 0)]

    while alive.any():
        n = len(chosen)
        if max_panels is not None and n >= max_panels:
            break
        if max_panels is None and energy >= e_stop:
            break
        # ---- ΔNPV ของทุก candidate (คำนวณพร้อมกันด้วย numpy)
        rev_now = revenue(energy, prm)
        d_rev = _revenue_after(energy, energy_of, prm) - rev_now
        d_inv = inverter_cost(PANEL_KWP * (n + 1), prm) - inverter_cost(PANEL_KWP * n, prm)
        has_l = (left >= 0) & placed[np.maximum(left, 0)]
        has_r = (right >= 0) & placed[np.maximum(right, 0)]
        d_runs = 1 - has_l.astype(int) - has_r.astype(int)
        gain = d_rev - prm.cost_panel - d_inv - prm.cost_run * d_runs
        gain[~alive] = -np.inf

        # ---- ลองตัวที่ดีที่สุดก่อน ถ้าทางเดินขาดก็ตัดทิ้งแล้วลองตัวถัดไป
        accepted = False
        for i in np.argsort(-gain, kind="stable"):
            if not np.isfinite(gain[i]):
                break
            p = cands[i]
            occupied[p.r:p.r2, p.c:p.c2] = True
            if checker.check(chosen + [p], occupied)[0]:
                accepted = True
                break
            occupied[p.r:p.r2, p.c:p.c2] = False
            alive[i] = False
        if not accepted:
            break

        chosen.append(p)
        placed[i] = True
        energy += p.energy
        runs += int(d_runs[i])
        alive[i] = False
        for j in conflicts[i]:
            alive[j] = False
        curve.append((len(chosen), npv(len(chosen), energy, prm, runs), energy, runs))

    # ---- เลือกจำนวนแผงที่ NPV สูงสุด (curve[k] = ผลเมื่อวาง k แผงแรก)
    best_k = max(range(len(curve)), key=lambda k: curve[k][1])
    return SolveResult(
        panels=chosen[:best_k],
        objective=curve[best_k][1],
        energy=curve[best_k][2],
        time_s=time.perf_counter() - t0,
        status="done",
        curve=curve,
    )


def _revenue_after(energy: float, energy_of: np.ndarray, prm: EconParams) -> np.ndarray:
    """รายได้(E + e_i) ของทุก candidate พร้อมกัน (economics.revenue แบบ vectorized)"""
    from economics import _annuity
    e = energy + energy_of
    s = np.minimum(e, prm.load_kwh)
    b = np.minimum(np.maximum(e - prm.load_kwh, 0.0), prm.export_cap_kwh)
    return (prm.price_self * s * _annuity(prm.discount, prm.years)
            + prm.price_export * b * _annuity(prm.discount, min(prm.export_years, prm.years)))


# =============================================================================
# Test — รันด้วย: python3 -m solvers.greedy
# =============================================================================
if __name__ == "__main__":
    from candidates import generate_candidates
    from conflict import build_conflicts
    from economics import PANEL_KWH_FULL, PARAMS
    from evaluate import count_runs, is_feasible, objective
    from rooftop import ROOF_TYPES, generate_instance, make_rect_roof

    # Test 1: หลังคาเล็ก 10x10 บ้าน -> ทุกแผงไม่โดนเงา NPV เพิ่มตลอด -> วางให้มากที่สุดที่ทางเดินยอม
    roof = make_rect_roof(10)
    cands = generate_candidates(roof)
    res = solve(roof, cands, build_conflicts(cands), PARAMS[20])
    ok, why = is_feasible(res.panels, roof)
    assert ok, why
    assert abs(res.objective - objective(res.panels, PARAMS[20])) < 1e-6
    print(f"Test 1 ผ่าน: หลังคา 10x10 วาง {len(res.panels)} แผง NPV {res.objective:,.0f} บาท")

    # Test 2: NPV ของคำตอบต้องเป็นค่าสูงสุดบนเส้น curve
    assert res.objective == max(c[1] for c in res.curve)
    print("Test 2 ผ่าน: คืนจำนวนแผงที่ NPV สูงสุดบนเส้น")

    # Test 3: หลังคาทดลองทุกแบบ -> ผ่าน is_feasible และรันซ้ำได้ผลเดิม
    print("\nGreedy บนหลังคาทดลอง:")
    for code, (shape, n) in ROOF_TYPES.items():
        roof, seed = generate_instance(code, 1)
        cands = generate_candidates(roof)
        conf = build_conflicts(cands)
        r1 = solve(roof, cands, conf, PARAMS[n])
        r2 = solve(roof, cands, conf, PARAMS[n])
        assert r1.panels == r2.panels
        ok, why = is_feasible(r1.panels, roof)
        assert ok, why
        assert abs(r1.objective - objective(r1.panels, PARAMS[n])) < 1e-6
        shaded = sum(1 for p in r1.panels if p.stopped)
        print(f"  {shape}{n} seed {seed}: วาง {len(r1.panels):3d} แผง {count_runs(r1.panels):2d} แถวราง (โดนเงา {shaded}) | "
              f"E = {r1.energy:9,.0f} หน่วย/ปี | NPV = {r1.objective:11,.0f} บาท | "
              f"ลองไป {len(r1.curve) - 1} แผง | {r1.time_s:.2f} s")
    print("Test 3 ผ่าน: ทุกคำตอบผ่าน is_feasible และรันซ้ำได้ผลเดิม")
