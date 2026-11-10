"""
solvers/greedy.py — Greedy: เลือกแผงที่ครอบช่องแสงดีมากที่สุดทีละแผงจนครบ p แผง

ใช้เป็น (1) ตัวเทียบขั้นต่ำ และ (2) คำตอบเริ่มต้นของ SA (ตาม proposal)

ขั้นตอน
    1. เรียง candidate ตาม coverage จากมากไปน้อย
    2. ไล่จากตัวแรก: ถ้าแผงนี้ยังไม่ถูกตัดทิ้ง -> วาง แล้วตัดแผงที่ทับกับมันทิ้งทั้งหมด
    3. หยุดเมื่อวางครบ p แผง หรือไม่มีแผงเหลือให้วาง

หมายเหตุ
    - coverage ของแผงไม่เปลี่ยนหลังวางแผงอื่น (เพราะห้ามทับกัน) ดังนั้น "เรียงครั้งเดียวแล้วไล่"
      ให้ผลเหมือนกับ "ทุกรอบหาแผงที่ดีที่สุดใหม่" แต่เร็วกว่ามาก
    - ถ้า coverage เท่ากัน จะเลือกตามลำดับที่ generate_candidates สร้าง (แถวบนก่อน, ซ้ายก่อน,
      แนวตั้งก่อน) เพราะ sort ของ Python เป็นแบบ stable -> ผลเหมือนเดิมทุกครั้ง ไม่มีความสุ่ม
    - จุดอ่อน: เลือกแผงที่ดีที่สุด "ตอนนี้" โดยไม่มองผลระยะยาว อาจทิ้งช่องว่างเล็ก ๆ ที่แผงอื่น
      วางไม่ลง -> บางหลังคาวางได้น้อยกว่า p_max (เช่น seed 101 วางได้ 51 จาก 61 แผง)

รัน test: python3 -m solvers.greedy   (รันจากโฟลเดอร์ rooftop-solar-optimization)
"""
from __future__ import annotations

import time

import numpy as np

from candidates import Panel       # ข้อมูลแผง (มี coverage = คะแนนของแผง)
from solvers import SolveResult    # รูปแบบผลลัพธ์กลางของทุก solver


# =============================================================================
# solve — Greedy หลัก
# =============================================================================
def solve(roof: np.ndarray, cands: list[Panel], conflicts: list[set[int]], p: int) -> SolveResult:
    """
    roof      : grid หลังคา (ไม่ได้ใช้ตรง ๆ แต่รับไว้ให้หน้าตาเหมือน solver อื่น)
    cands     : candidate ทั้งหมดจาก candidates.py
    conflicts : conflicts[i] = แผงที่ทับกับแผง i (จาก conflict.build_conflicts)
    p         : จำนวนแผงสูงสุดที่วางได้
    คืนค่า    : SolveResult (แผงที่เลือก, Z, เวลา)
    """
    t0 = time.perf_counter()                    # เริ่มจับเวลา (เกณฑ์ประเมินข้อ 2)

    # ---- ① เรียง index ของ candidate ตาม coverage จากมากไปน้อย
    #        ใส่เครื่องหมายลบ (-coverage) เพื่อให้ sort เรียงจากมากไปน้อย
    #        coverage เท่ากัน -> คงลำดับเดิม (stable sort) -> ผลเหมือนเดิมทุกครั้ง
    order = sorted(range(len(cands)), key=lambda i: -cands[i].coverage)

    # blocked[i] = True แปลว่าแผง i ทับกับแผงที่วางไปแล้ว -> ห้ามวาง
    blocked = [False] * len(cands)
    chosen: list[Panel] = []                    # แผงที่เลือกวาง

    # ---- ② ไล่วางทีละแผง จากแผงคะแนนสูงสุดลงมา
    for i in order:
        if len(chosen) == p:                    # วางครบ p แผงแล้ว -> หยุด
            break
        if blocked[i]:                          # ทับกับแผงที่วางไปแล้ว -> ข้าม
            continue

        chosen.append(cands[i])                 # วางแผงนี้

        # ตัดแผงที่ทับกับแผงนี้ทิ้งทั้งหมด
        # ใช้ conflicts ที่คำนวณไว้ล่วงหน้า -> ไม่ต้องเทียบกับทุกแผงที่วางไปแล้ว
        for j in conflicts[i]:
            blocked[j] = True

    # ---- ③ คืนผล (ถ้าแผงหมดก่อนครบ p ก็คืนเท่าที่วางได้ ซึ่งยังถูกเงื่อนไข ≤ p)
    return SolveResult(
        panels=chosen,
        objective=sum(pn.coverage for pn in chosen),   # Z = ผลรวม coverage
        time_s=time.perf_counter() - t0,
        status="done",
    )


# =============================================================================
# Test — รันด้วย: python3 -m solvers.greedy  (จากโฟลเดอร์ rooftop-solar-optimization)
# =============================================================================
if __name__ == "__main__":
    from candidates import generate_candidates
    from conflict import build_conflicts
    from evaluate import coverage_percent, is_feasible
    from rooftop import ROOF_TYPES, generate_instance, make_rect_roof

    # Test 1: 6x6 แสงดีทั้งหมด ไม่จำกัด p -> greedy ต้องวางเต็มได้ 6 แผง = 36 ช่อง
    roof = make_rect_roof(6)
    cands = generate_candidates(roof)
    res = solve(roof, cands, build_conflicts(cands), p=100)
    assert res.objective == 36 and len(res.panels) == 6
    print("Test 1 ผ่าน: หลังคา 6x6 วางเต็มได้ 6 แผง")

    # Test 2: ต้องไม่เกิน p และเลือกแผงคะแนนสูงก่อน
    res = solve(roof, cands, build_conflicts(cands), p=2)
    assert len(res.panels) == 2 and res.objective == 12
    print("Test 2 ผ่าน: p = 2 วาง 2 แผง ได้ Z = 12")

    # Test 3: รันซ้ำต้องได้ผลเดิม (ไม่มีความสุ่ม) และคำตอบต้องผ่าน evaluate ทุกหลังคา
    #         ใช้ p ใหญ่มาก ๆ เพื่อดูว่า greedy วางได้มากสุดกี่แผงก่อนแผงหมด
    print("\nGreedy บนหลังคาทดลอง (p = จำนวนมาก ๆ เพื่อดูว่าวางได้กี่แผง):")
    for code, (shape, n) in ROOF_TYPES.items():
        roof, seed = generate_instance(code, 1)
        cands = generate_candidates(roof)
        conf = build_conflicts(cands)
        r1 = solve(roof, cands, conf, p=10_000)
        r2 = solve(roof, cands, conf, p=10_000)
        assert r1.panels == r2.panels                       # รันซ้ำได้ผลเดิม
        ok, why = is_feasible(r1.panels, roof, p=10_000)    # กรรมการตรวจคำตอบ
        assert ok, why
        print(f"  {shape}{n} seed {seed}: วาง {len(r1.panels):3d} แผง | Z = {r1.objective:4d} | "
              f"coverage {coverage_percent(r1.panels, roof):5.1f}% | {r1.time_s * 1000:.1f} ms")
    print("Test 3 ผ่าน: ผลเหมือนเดิมทุกครั้ง และทุกคำตอบผ่าน is_feasible")
