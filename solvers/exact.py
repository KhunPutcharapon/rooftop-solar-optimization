"""
solvers/exact.py — Exact baseline ด้วย OR-Tools CP-SAT (BIP ตาม Zhong & Tong 2020, Model 2)

หาคำตอบที่ดีที่สุดจริง แล้วใช้เป็นค่าอ้างอิงวัดว่า Greedy / SA ห่างจาก optimal เท่าไหร่

ตัวแปร   X_i ∈ {0,1}   = วาง candidate i หรือไม่  (i แทนคู่ (j,k) ในเปเปอร์)
เป้าหมาย max  Z = Σ e_i · X_i
เงื่อนไข  Σ_{i ครอบช่อง c} X_i ≤ 1   ทุกช่อง c   (แต่ละช่องถูกทับได้ไม่เกิน 1 แผง)
          Σ X_i ≤ p                             (วางได้ไม่เกิน p แผง)

หมายเหตุ: เปเปอร์เขียนเงื่อนไขห้ามทับเป็นแบบ conflict zone (constraint 9) ส่วนในที่นี้เขียน
แบบ "ต่อช่อง" ซึ่งให้เซตคำตอบที่ถูกต้องเท่ากันทุกประการ แต่จำนวน constraint น้อยกว่าและ solver
แก้ได้เร็วกว่า

การรัน 
ติดตั้ง:  python3 -m pip install ortools
รัน python3 -m solvers.exact   (รันจากโฟลเดอร์ rooftop-solar-optimization)
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from candidates import Panel                  # ข้อมูลแผง (มี coverage = e_i)
from conflict import cell_to_candidates       # ช่องไหนมีแผงไหนครอบบ้าง -> ใช้สร้างเงื่อนไขห้ามทับ
from solvers import SolveResult               # รูปแบบผลลัพธ์กลางของทุก solver


# =============================================================================
# 1) _build_and_solve — สร้างโมเดล BIP แล้วส่งให้ CP-SAT แก้ (แกนกลางของไฟล์)
# =============================================================================
def _build_and_solve(cands: list[Panel], weights: list[int], p: int | None,
                     time_limit: float, seed: int, workers: int) -> SolveResult:
    """
    cands      : candidate ทั้งหมดจาก candidates.py
    weights    : คะแนนของแต่ละแผงในสมการเป้าหมาย (solve ใช้ coverage, max_panels ใช้ 1)
    p          : จำนวนแผงสูงสุด (None = ไม่จำกัด)
    time_limit : เวลาสูงสุดที่ให้ solver ใช้ (วินาที)
    seed       : random seed ของ solver -> ผลเหมือนเดิมทุกครั้ง
    workers    : จำนวน CPU core ที่ให้ solver ใช้พร้อมกัน
    """
    # import ไว้ในฟังก์ชัน: ไฟล์อื่นที่ import exact (เช่น brute_force) ยังใช้ได้แม้ไม่มี ortools
    from ortools.sat.python import cp_model

    t0 = time.perf_counter()
    model = cp_model.CpModel()

    # ---- ① ตัวแปร X_i: 1 ตัวต่อ 1 candidate (1 = วาง, 0 = ไม่วาง)
    #        หลังคา 20x20 มี ~500 candidate -> ~500 ตัวแปร
    x = [model.NewBoolVar(f"x{i}") for i in range(len(cands))]

    # ---- ② เงื่อนไขห้ามทับ (เงื่อนไขการวางข้อ 2):
    #        ช่องไหนมีหลายแผงครอบ -> เลือกแผงเหล่านั้นได้รวมกันไม่เกิน 1 แผง
    #        (ช่องที่มีแผงครอบแค่ 1 แผงไม่ต้องใส่ เพราะทับกับใครไม่ได้อยู่แล้ว)
    for members in cell_to_candidates(cands).values():
        if len(members) > 1:
            model.AddAtMostOne(x[i] for i in members)

    # ---- ③ เงื่อนไขจำนวนแผง: Σ X_i ≤ p
    if p is not None:
        model.Add(sum(x) <= p)

    # ---- ④ เป้าหมาย: max Σ weight_i · X_i
    model.Maximize(sum(w * xi for w, xi in zip(weights, x)))

    # ---- ⑤ ตั้งค่า solver แล้วสั่งแก้
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit   # หมดเวลา -> คืนคำตอบที่ดีที่สุดที่หาเจอ
    solver.parameters.random_seed = seed                 # ผลเหมือนเดิมทุกครั้ง
    solver.parameters.num_workers = workers              # ค้นหาหลายทางพร้อมกัน
    status = solver.Solve(model)
    elapsed = time.perf_counter() - t0

    # ---- ⑥ อ่านผล
    # OPTIMAL  = พิสูจน์แล้วว่าดีที่สุด
    # FEASIBLE = หมดเวลาก่อนพิสูจน์ได้ แต่มีคำตอบที่ถูกกฎ
    # อื่น ๆ   = ไม่ได้คำตอบเลย -> คืนผลว่าง
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return SolveResult(time_s=elapsed, status=solver.StatusName(status))

    chosen = [cands[i] for i in range(len(cands)) if solver.Value(x[i])]   # แผงที่ X_i = 1
    return SolveResult(
        panels=chosen,
        objective=sum(pn.coverage for pn in chosen),   # Z คิดจาก coverage เสมอ (ไม่ใช่ weights)
        time_s=elapsed,
        optimal=(status == cp_model.OPTIMAL),
        bound=solver.BestObjectiveBound(),             # ค่าเป้าหมายสูงสุดที่ยังเป็นไปได้
        status=solver.StatusName(status),
    )


# =============================================================================
# 2) solve — หา Z* (คะแนนสูงสุดเมื่อวาง p แผง)
# =============================================================================
def solve(roof: np.ndarray, cands: list[Panel], p: int, time_limit: float = 300.0,
          seed: int = 0, workers: int = 8) -> SolveResult:
    """หาคำตอบที่ดีที่สุด Z* สำหรับ p แผง -> ใช้คำนวณ Optimality Gap ของ Greedy / SA
    คะแนนของแต่ละแผง = coverage (จำนวนช่องแสงดีที่ครอบ 0-6)"""
    return _build_and_solve(cands, [c.coverage for c in cands], p, time_limit, seed, workers)


# =============================================================================
# 3) max_panels — หา p_max (จำนวนแผงสูงสุดที่วางได้โดยไม่ทับกัน)
# =============================================================================
def max_panels(roof: np.ndarray, cands: list[Panel], time_limit: float = 300.0,
               seed: int = 0, workers: int = 8) -> SolveResult:
    """หาจำนวนแผงสูงสุดที่วางได้โดยไม่ทับกัน (ใช้กำหนด p = 50% / 100%)
    ใช้ model เดียวกัน แต่ให้น้ำหนักทุกแผง = 1 และไม่จำกัด p
    -> maximize คะแนนรวม = วางแผงให้ได้จำนวนมากที่สุด
    -> SolveResult.objective = จำนวนแผงสูงสุด"""
    res = _build_and_solve(cands, [1] * len(cands), None, time_limit, seed, workers)
    res.objective = len(res.panels)        # เปลี่ยนจาก Z เป็น "จำนวนแผง"
    return res


# =============================================================================
# 4) brute_force — ไล่ทุกการจัดวาง ไว้ตรวจว่าโมเดล BIP เขียนถูก (หลังคาเล็กเท่านั้น)
# =============================================================================
def brute_force(roof: np.ndarray, cands: list[Panel], p: int) -> int:
    """ไล่ทุกการจัดวางบนหลังคาเล็ก ๆ เพื่อเช็คว่า exact ถูกต้อง (ห้ามใช้กับหลังคาใหญ่)

    วิธีคิด: เดินทีละช่องตามแถว (ซ้าย->ขวา, บน->ล่าง) แต่ละช่องตัดสินใจว่า
        - ไม่วางแผงที่มีมุมบนซ้ายตรงช่องนี้  หรือ
        - วางแผงตั้ง / แผงนอน ที่มุมนี้ (ถ้าไม่ทับแผงที่วางไปแล้ว)
    ทุกการจัดวางจะถูกนับครั้งเดียวพอดี เพราะแผงแต่ละแผงมีมุมบนซ้ายได้ที่เดียว
    คืนค่า: Z สูงสุดที่หาได้ (ไม่เกิน p แผง)
    """
    # จัดกลุ่ม candidate ตามมุมบนซ้าย: (r, c) -> [แผงตั้ง, แผงนอน]
    by_corner = defaultdict(list)
    for c in cands:
        by_corner[(c.r, c.c)].append(c)

    positions = [(r, c) for r in range(roof.shape[0]) for c in range(roof.shape[1])]
    used = np.zeros(roof.shape, dtype=bool)     # ช่องที่ถูกแผงจองแล้ว
    best = 0

    def dfs(k: int, left: int, z: int) -> None:
        """k = ช่องที่กำลังตัดสินใจ, left = วางได้อีกกี่แผง, z = คะแนนตอนนี้"""
        nonlocal best
        best = max(best, z)
        if k == len(positions) or left == 0:   # เดินครบทุกช่อง หรือวางครบ p แล้ว
            return
        dfs(k + 1, left, z)                     # ทางเลือก 1: ไม่วางแผงที่มุมนี้
        for pn in by_corner.get(positions[k], []):
            area = used[pn.r:pn.r2, pn.c:pn.c2]
            if not area.any():                  # ทางเลือก 2: วางได้ถ้าไม่ทับ
                area[:] = True                  # จอง
                dfs(k + 1, left - 1, z + pn.coverage)
                area[:] = False                 # คืนช่อง (backtrack) แล้วลองทางอื่น

    dfs(0, p, 0)
    return best


# =============================================================================
# Test — รันด้วย: python3 -m solvers.exact (จากโฟลเดอร์ rooftop-solar-optimization)
# =============================================================================
if __name__ == "__main__":
    from candidates import generate_candidates
    from rooftop import OBSTACLE, ROOF_TYPES, SHADE, generate_instance, make_rect_roof

    # Test 1: 6x4 แสงดีทั้งหมด -> วางได้สูงสุด 4 แผง, Z* = 24
    roof = make_rect_roof(6)[:, :4]
    cands = generate_candidates(roof)
    assert max_panels(roof, cands).objective == 4
    assert solve(roof, cands, p=4).objective == 24
    print("Test 1 ผ่าน: หลังคา 6x4 วางได้ 4 แผง ครอบ 24/24 ช่อง")

    # Test 2: 6x6 -> 6 แผง; ถ้าจำกัด p = 2 ต้องได้ Z* = 12 (เงื่อนไข p ทำงาน)
    roof = make_rect_roof(6)
    cands = generate_candidates(roof)
    assert max_panels(roof, cands).objective == 6
    assert solve(roof, cands, p=2).objective == 12
    print("Test 2 ผ่าน: หลังคา 6x6 วางได้ 6 แผง และ p=2 ได้ Z*=12")

    # Test 3: เทียบกับ brute force บนหลังคาเล็กที่มีเงาและสิ่งกีดขวาง
    #         ต้อง optimal และ Z* ตรงกันทุกกรณี -> ยืนยันว่าสมการ BIP ถูก
    rng = np.random.default_rng(7)
    for t in range(5):
        roof = make_rect_roof(6)[:5, :]
        roof[rng.random(roof.shape) < 0.15] = SHADE
        roof[rng.random(roof.shape) < 0.05] = OBSTACLE
        cands = generate_candidates(roof)
        for p in (2, 3, 5):
            res = solve(roof, cands, p)
            assert res.optimal and res.objective == brute_force(roof, cands, p), (t, p)
    print("Test 3 ผ่าน: Exact ตรงกับ brute force ทุกกรณี (5 หลังคา x 3 ค่า p)")

    # จำนวนแผงสูงสุดของหลังคาจริงทั้ง 12 หลัง
    print("\nจำนวนแผงสูงสุด (p_max) ของหลังคาทดลอง:")
    for code, (shape, n) in ROOF_TYPES.items():
        for idx in (1, 2, 3):
            roof, seed = generate_instance(code, idx)
            cands = generate_candidates(roof)
            res = max_panels(roof, cands, time_limit=60)
            flag = "optimal" if res.optimal else f"ยังไม่ optimal (bound {res.bound:.0f})"
            print(f"  {shape}{n} หลังที่ {idx} (seed {seed}): p_max = {res.objective:3d} "
                  f"| p50% = {res.objective // 2:3d} | {res.time_s:5.1f} s | {flag}")
