"""
evaluate.py — ขั้นที่ 3 Objective and Constraints ("กรรมการ" ของทุกโมเดล)

ตรวจคำตอบของ Greedy / SA / Exact ด้วยเกณฑ์เดียวกัน แยกจากโค้ดของโมเดล
ถ้าโมเดลมีบั๊ก (เช่น SA ย้ายแผงแล้วลืมเช็คว่าทับกัน) ไฟล์นี้จะจับได้

    Z        = Σ e(j,k) · X(j,k)                     (คะแนนรวมของทุกแผงที่วาง)
    Coverage = Z / (จำนวนช่องรับแสงดีทั้งหมด) × 100%  (เกณฑ์ประเมินข้อ 1)
    Gap      = (Z* − Z) / Z* × 100%                  (เกณฑ์ประเมินข้อ 3, Z* จาก Exact)
"""
from __future__ import annotations

import numpy as np

from candidates import Panel
from rooftop import GOOD, OBSTACLE, OUTSIDE


# =============================================================================
# 1) objective — คะแนนรวม Z
# =============================================================================
def objective(solution: list[Panel]) -> int:
    """Z = ผลรวม coverage ของทุกแผงที่วาง  เช่น แผง 6, 6, 4 -> Z = 16"""
    return sum(p.coverage for p in solution)


# =============================================================================
# 2) coverage_percent — ครอบช่องแสงดีได้กี่ %
# =============================================================================
def total_good(roof: np.ndarray) -> int:
    """จำนวนช่องรับแสงดีทั้งหลังคา (= ตัวหารของ Coverage)"""
    return int((roof == GOOD).sum())


def coverage_percent(solution: list[Panel], roof: np.ndarray) -> float:
    """Coverage = Z / จำนวนช่องแสงดีทั้งหมด × 100  เช่น 300 / 340 -> 88.2%"""
    good = total_good(roof)
    return 100.0 * objective(solution) / good if good else 0.0


# =============================================================================
# 3) optimality_gap — ห่างจากคำตอบที่ดีที่สุดกี่ %
# =============================================================================
def optimality_gap(z: int, z_star: int) -> float:
    """Gap = (Z* − Z) / Z* × 100   เช่น Exact 310, Greedy 300 -> 3.2%
    Z* = 0 แปลว่าหลังคาไม่มีที่ให้ได้คะแนน ทุกวิธีจึงเท่ากันหมด -> gap 0"""
    if z_star == 0:
        return 0.0
    return 100.0 * (z_star - z) / z_star


# =============================================================================
# 4) is_feasible — คำตอบถูกกฎไหม (ตรวจเงื่อนไขการวางครบทั้ง 5 ข้อ + จำนวนแผง)
# =============================================================================
def is_feasible(solution: list[Panel], roof: np.ndarray, p: int) -> tuple[bool, str]:
    """
    คืน (True, "") ถ้าถูกทุกเงื่อนไข หรือ (False, เหตุผล) ถ้าผิดข้อใดข้อหนึ่ง

    ตรวจจากหลังคาจริงโดยตรง ไม่เชื่อค่าที่โมเดลส่งมา (เช่น ค่า coverage ในแผง)
    """
    rows, cols = roof.shape

    # จำนวนแผงต้องไม่เกิน p
    if len(solution) > p:
        return False, f"วาง {len(solution)} แผง เกิน p = {p}"

    # owner[r, c] = หมายเลขแผงที่จองช่องนี้ไว้ (-1 = ยังว่าง) ใช้ตรวจการซ้อนทับ
    owner = np.full(roof.shape, -1, dtype=int)

    for k, pn in enumerate(solution):
        name = f"แผง #{k} {pn.orientation} ที่ ({pn.r},{pn.c})"

        # ขนาดแผงต้องเป็น 3x2 หรือ 2x3 เท่านั้น
        if sorted((pn.h, pn.w)) != [2, 3]:
            return False, f"{name} มีขนาด {pn.h}x{pn.w} ไม่ใช่ 3x2 / 2x3"

        # เงื่อนไข 1: อยู่ในขอบ array
        if pn.r < 0 or pn.c < 0 or pn.r2 > rows or pn.c2 > cols:
            return False, f"{name} ล้นขอบหลังคา"

        area = roof[pn.r:pn.r2, pn.c:pn.c2]

        # เงื่อนไข 1: ไม่ทับช่องนอกหลังคา (รอยเว้าตัว L)
        if (area == OUTSIDE).any():
            return False, f"{name} ล้นออกนอกหลังคา"

        # เงื่อนไข 3: ไม่ทับสิ่งกีดขวาง
        if (area == OBSTACLE).any():
            return False, f"{name} ทับสิ่งกีดขวาง"

        # เงื่อนไข 4: coverage ที่โมเดลส่งมาต้องตรงกับจำนวนช่องแสงดีจริง
        real = int((area == GOOD).sum())
        if pn.coverage != real:
            return False, f"{name} บอก coverage = {pn.coverage} แต่ครอบช่องแสงดีจริง {real} ช่อง"

        # เงื่อนไข 5: ต้องครอบช่องแสงดีอย่างน้อย 1 ช่อง
        if real == 0:
            return False, f"{name} อยู่ในเงาทั้งแผง"

        # เงื่อนไข 2: ไม่ซ้อนทับกับแผงที่ตรวจไปแล้ว
        taken = owner[pn.r:pn.r2, pn.c:pn.c2]
        if (taken >= 0).any():
            other = int(taken[taken >= 0][0])
            return False, f"{name} ทับกับแผง #{other}"
        taken[:] = k                                   # จองช่องให้แผงนี้

    return True, ""


# =============================================================================
# 5) report — สรุปผลของคำตอบ 1 ชุด (ใช้ใน experiments.py และพิมพ์ดู)
# =============================================================================
def report(solution: list[Panel], roof: np.ndarray, p: int,
           z_star: int | None = None, time_s: float | None = None) -> dict:
    ok, reason = is_feasible(solution, roof, p)
    z = objective(solution)
    out = {
        "feasible": ok,
        "reason": reason,
        "n_panels": len(solution),
        "Z": z,
        "total_good": total_good(roof),
        "coverage_%": round(coverage_percent(solution, roof), 2),
    }
    if z_star is not None:
        out["Z*"] = z_star
        out["gap_%"] = round(optimality_gap(z, z_star), 2)
    if time_s is not None:
        out["time_s"] = round(time_s, 4)
    return out


# =============================================================================
# Test — รันด้วย: python3 evaluate.py
# =============================================================================
if __name__ == "__main__":
    from rooftop import SHADE, make_L_roof, make_rect_roof

    roof = make_rect_roof(6)                       # 6x6 แสงดีทั้งหมด = 36 ช่อง
    a = Panel(0, 0, 3, 2, 6)
    b = Panel(0, 2, 3, 2, 6)
    c = Panel(3, 0, 2, 3, 6)

    # Test 1: สูตรคะแนน
    assert objective([a, b, c]) == 18
    assert abs(coverage_percent([a, b, c], roof) - 50.0) < 1e-9        # 18 / 36
    assert abs(optimality_gap(300, 310) - 100 * 10 / 310) < 1e-9       # ≈ 3.23%
    assert optimality_gap(310, 310) == 0 and optimality_gap(0, 0) == 0
    print("Test 1 ผ่าน: Z, Coverage %, Gap คำนวณถูกต้อง")

    # Test 2: คำตอบที่ถูกกฎต้องผ่าน (รวมถึงคำตอบว่าง)
    assert is_feasible([a, b, c], roof, p=3) == (True, "")
    assert is_feasible([], roof, p=3) == (True, "")
    print("Test 2 ผ่าน: คำตอบถูกกฎผ่านการตรวจ")

    # Test 3: คำตอบที่ผิดแต่ละแบบต้องถูกจับได้ พร้อมเหตุผลที่ถูกต้อง
    roof_ob = make_rect_roof(6); roof_ob[1, 1] = OBSTACLE
    roof_sh = make_rect_roof(6); roof_sh[:3, :2] = SHADE
    cases = [
        ([a, b, c], roof, 2, "เกิน p"),
        ([a, Panel(1, 1, 2, 3, 6)], roof, 5, "ทับกับแผง #0"),
        ([Panel(5, 0, 3, 2, 6)], roof, 5, "ล้นขอบ"),
        ([Panel(0, 0, 3, 2, 6)], roof_ob, 5, "ทับสิ่งกีดขวาง"),
        ([Panel(0, 0, 3, 2, 0)], roof_sh, 5, "อยู่ในเงาทั้งแผง"),
        ([Panel(0, 0, 3, 2, 99)], roof, 5, "coverage = 99"),
        ([Panel(0, 0, 3, 3, 9)], roof, 5, "ไม่ใช่ 3x2"),
        ([Panel(0, 10, 3, 2, 6)], make_L_roof(20), 5, "นอกหลังคา"),
    ]
    for sol, rf, p, keyword in cases:
        ok, reason = is_feasible(sol, rf, p)
        assert not ok and keyword in reason, (keyword, reason)
        print(f"    จับได้: {reason}")
    print("Test 3 ผ่าน: จับคำตอบผิดได้ทั้ง 8 แบบ")

    # Test 4: report
    print("\nตัวอย่าง report:", report([a, b, c], roof, p=3, z_star=36, time_s=0.0123))
