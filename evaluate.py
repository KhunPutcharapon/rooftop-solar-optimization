"""
evaluate.py — ขั้นที่ 3 Objective and Constraints ("กรรมการ" ของทุกโมเดล)

ตรวจคำตอบของทุก solver ด้วยเกณฑ์เดียวกัน โดยคำนวณทุกอย่างใหม่จากหลังคาจริง
ไม่เชื่อค่าที่ solver ส่งมา (เช่น energy ในแผง) ถ้า solver มีบั๊ก ไฟล์นี้จะจับได้

    เป้าหมาย   NPV = Σ(t=1..25) [p_self·S + 2.20·B_t] / 1.065^t − C   (economics.npv)
    เกณฑ์ 1    NPV ของคำตอบ
    เกณฑ์ 2    จำนวนแผงที่เหมาะสม (n ของคำตอบที่ NPV สูงสุด)
    เกณฑ์ 3    เวลาที่ใช้
    เกณฑ์ 4    Gap = (NPV* − NPV) / |NPV*| × 100%   (NPV* จาก Exact)
"""
from __future__ import annotations

import numpy as np

from candidates import MAX_SHADED_FRACTION, PANEL_SIZE, Panel, panel_energy, stopped_strips
from economics import EconParams, breakdown, npv
from rooftop import SHADE, placeable_mask
from walkway import WalkwayChecker


# =============================================================================
# 1) ค่าเป้าหมาย
# =============================================================================
def total_energy(solution: list[Panel]) -> float:
    """E = ผลรวมไฟที่ทุกแผงผลิตได้ต่อปี"""
    return sum(p.energy for p in solution)


def left_neighbor(p: Panel) -> Panel:
    """แผงแนวเดียวกันที่วางชิดทางซ้ายพอดี (อยู่แถวรางเดียวกัน)"""
    return Panel(p.r, p.c - p.w, p.h, p.w)


def rail_runs(solution: list[Panel]) -> list[list[Panel]]:
    """แบ่งแผงเป็นแถวราง: แต่ละแถว = แผงแนวเดียวกัน แถวเดียวกัน วางชิดกันต่อเนื่อง (เรียงซ้ายไปขวา)"""
    runs: list[list[Panel]] = []
    for p in sorted(solution, key=lambda q: (q.r, q.h, q.w, q.c)):
        last = runs[-1][-1] if runs else None
        if last and (last.r, last.h, last.w) == (p.r, p.h, p.w) and last.c2 == p.c:
            runs[-1].append(p)
        else:
            runs.append([p])
    return runs


def count_runs(solution: list[Panel]) -> int:
    """R = จำนวนแถวราง = จำนวนแผงที่ไม่มีแผงแนวเดียวกันชิดทางซ้าย (= แผงหัวแถว)"""
    keys = {(p.r, p.c, p.h, p.w) for p in solution}
    return sum(1 for p in solution if (p.r, p.c - p.w, p.h, p.w) not in keys)


def objective(solution: list[Panel], prm: EconParams) -> float:
    """NPV ของคำตอบ"""
    return npv(len(solution), total_energy(solution), prm, count_runs(solution))


def optimality_gap(value: float, best: float) -> float:
    """Gap = (NPV* − NPV) / |NPV*| × 100  เช่น Exact 440,000 Greedy 430,000 -> 2.27%"""
    if abs(best) < 1e-9:
        return 0.0
    return 100.0 * (best - value) / abs(best)


# =============================================================================
# 2) is_feasible — ตรวจเงื่อนไขการวางครบ 6 ข้อ
# =============================================================================
def is_feasible(solution: list[Panel], roof: np.ndarray,
                checker: WalkwayChecker | None = None) -> tuple[bool, str]:
    """คืน (True, "") ถ้าถูกทุกเงื่อนไข หรือ (False, เหตุผล)"""
    rows, cols = roof.shape
    ok_cells = placeable_mask(roof)
    shade = roof == SHADE
    owner = np.full(roof.shape, -1, dtype=int)
    max_shaded = int(np.ceil(PANEL_SIZE[0] * PANEL_SIZE[1] * MAX_SHADED_FRACTION)) - 1

    for k, pn in enumerate(solution):
        name = f"แผง #{k} {pn.orientation} ที่ ({pn.r},{pn.c})"
        if sorted((pn.h, pn.w)) != sorted(PANEL_SIZE):
            return False, f"{name} มีขนาด {pn.h}x{pn.w} ไม่ใช่ 4x2 / 2x4"
        if pn.r < 0 or pn.c < 0 or pn.r2 > rows or pn.c2 > cols:
            return False, f"{name} ล้นขอบหลังคา"
        # ข้อ 1, 3, 4: ทุกช่องต้องวางได้ (บนหลังคา ไม่ใช่สิ่งกีดขวาง ไม่อยู่ในระยะร่น)
        if not ok_cells[pn.r:pn.r2, pn.c:pn.c2].all():
            return False, f"{name} ทับช่องที่วางไม่ได้ (นอกหลังคา / สิ่งกีดขวาง / ระยะร่น)"
        # ข้อ 6: เงาไม่ถึง 50% ของแผง และไฟที่แผงบอกต้องตรงกับที่คำนวณจริง
        blk = shade[pn.r:pn.r2, pn.c:pn.c2]
        if int(blk.sum()) > max_shaded:
            return False, f"{name} โดนเงา {int(blk.sum())} ช่อง (ตั้งแต่ 50% ของแผง)"
        real = panel_energy(stopped_strips(blk))
        if abs(pn.energy - real) > 1e-6:
            return False, f"{name} บอกไฟ {pn.energy:.1f} แต่คำนวณจริงได้ {real:.1f}"
        # ข้อ 2: ไม่ซ้อนทับ
        taken = owner[pn.r:pn.r2, pn.c:pn.c2]
        if (taken >= 0).any():
            return False, f"{name} ทับกับแผง #{int(taken[taken >= 0][0])}"
        taken[:] = k

    # ข้อ 5: ทางเดินซ่อมบำรุง
    checker = checker or WalkwayChecker(roof)
    ok, bad = checker.check(solution, occupied=owner >= 0)
    if not ok:
        pn = solution[bad]
        return False, f"แผง #{bad} ที่ ({pn.r},{pn.c}) เดินไปถึงไม่ได้ (ไม่มีทางเดินติดแผง)"
    return True, ""


# =============================================================================
# 3) report — สรุปผลของคำตอบ 1 ชุด
# =============================================================================
def report(solution: list[Panel], roof: np.ndarray, prm: EconParams,
           npv_star: float | None = None, time_s: float | None = None,
           checker: WalkwayChecker | None = None) -> dict:
    ok, reason = is_feasible(solution, roof, checker)
    e = total_energy(solution)
    runs = count_runs(solution)
    out = {"feasible": ok, "reason": reason, **breakdown(len(solution), e, prm, runs),
           "shaded_panels": sum(1 for p in solution if p.stopped)}
    if npv_star is not None:
        out["npv*"] = round(npv_star)
        out["gap_%"] = round(optimality_gap(npv(len(solution), e, prm, runs), npv_star), 3)
    if time_s is not None:
        out["time_s"] = round(time_s, 4)
    return out


# =============================================================================
# Test — รันด้วย: python3 evaluate.py
# =============================================================================
if __name__ == "__main__":
    from economics import PANEL_KWH_FULL, PARAMS
    from rooftop import OBSTACLE, make_rect_roof

    prm = PARAMS[20]
    roof = make_rect_roof(12)                       # วงใน 1..10 วางได้
    a = Panel(1, 1, 4, 2)
    b = Panel(1, 4, 4, 2)                           # เว้นคอลัมน์ 3 เป็นทางเดิน
    c = Panel(6, 1, 2, 4)

    # Test 1: ค่าเป้าหมาย
    assert abs(total_energy([a, b, c]) - 3 * PANEL_KWH_FULL) < 1e-9
    assert count_runs([a, b, c]) == 3                       # a, b ไม่ชิดกัน (เว้นคอลัมน์ 3)
    assert count_runs([Panel(1, 1, 4, 2), Panel(1, 3, 4, 2), Panel(1, 5, 4, 2)]) == 1
    sol = [Panel(1, 1, 4, 2), Panel(1, 3, 4, 2), Panel(1, 6, 4, 2), Panel(6, 1, 2, 4)]
    assert len(rail_runs(sol)) == count_runs(sol) == 3
    assert abs(objective([a, b, c], prm) - npv(3, 3 * PANEL_KWH_FULL, prm, 3)) < 1e-9
    assert abs(optimality_gap(430_000, 440_000) - 100 * 10_000 / 440_000) < 1e-9
    print("Test 1 ผ่าน: E, จำนวนแถวราง, NPV, Gap คำนวณถูกต้อง")

    # Test 2: คำตอบที่ถูกกฎต้องผ่าน (รวมคำตอบว่าง)
    assert is_feasible([a, b, c], roof) == (True, "")
    assert is_feasible([], roof) == (True, "")
    print("Test 2 ผ่าน: คำตอบถูกกฎผ่านการตรวจ")

    # Test 3: คำตอบผิดแต่ละแบบต้องถูกจับได้
    roof_ob = make_rect_roof(12); roof_ob[2, 2] = OBSTACLE
    roof_sh = make_rect_roof(12); roof_sh[1:5, 1] = SHADE
    roof_sh3 = make_rect_roof(12); roof_sh3[1, 1] = SHADE
    walled = [Panel(r, cc, 4, 2) for r in (1, 5) for cc in range(1, 11, 2)] + [Panel(9, 1, 2, 4)]
    cases = [
        ([a, Panel(2, 2, 2, 4)], roof, "ทับกับแผง #0"),
        ([Panel(9, 1, 4, 2)], roof, "ล้นขอบ"),
        ([Panel(0, 1, 4, 2)], roof, "ระยะร่น"),
        ([a], roof_ob, "สิ่งกีดขวาง"),
        ([a], roof_sh, "โดนเงา 4 ช่อง"),
        ([a], roof_sh3, "บอกไฟ"),
        ([Panel(1, 1, 3, 2)], roof, "ไม่ใช่ 4x2"),
        (walled, make_rect_roof(12), "เดินไปถึงไม่ได้"),
    ]
    for sol, rf, keyword in cases:
        ok, reason = is_feasible(sol, rf)
        assert not ok and keyword in reason, (keyword, reason)
        print(f"    จับได้: {reason}")
    print("Test 3 ผ่าน: จับคำตอบผิดได้ทั้ง 8 แบบ")

    print("\nตัวอย่าง report:", report([a, b, c], roof, prm, npv_star=200_000, time_s=0.012))
