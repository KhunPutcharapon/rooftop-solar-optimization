"""
candidates.py — ขั้นที่ 2 Panel Configuration & Candidate Generation

แผง 3 x 2 ช่อง (1.8 x 1.2 ม.) วางได้ 2 แนว: แนวตั้ง (3x2) และแนวนอน (2x3)
แต่ละ candidate = (ตำแหน่ง j, แนว k) และ coverage = e(j,k) = จำนวนช่องรับแสงดีที่ครอบ

เงื่อนไขการวางที่ตรวจในไฟล์นี้ (ตาม proposal):
    1. แผงต้องอยู่ภายในขอบเขตหลังคา      -> ห้ามทับช่อง OUTSIDE / ห้ามล้น array
    3. แผงต้องไม่ทับสิ่งกีดขวาง            -> ห้ามทับช่อง OBSTACLE
    4. วางทับร่มเงาได้แต่ไม่นับคะแนน       -> coverage นับเฉพาะ GOOD
    5. ต้องครอบช่องรับแสงดีอย่างน้อย 1 ช่อง -> ตัด candidate ที่ coverage = 0
(เงื่อนไขข้อ 2 ห้ามซ้อนทับ อยู่ใน conflict.py และใน constraint ของ exact.py)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rooftop import GOOD, OBSTACLE, OUTSIDE

# ขนาดแผงในหน่วย "ช่อง" ของแนวตั้ง: 3 แถว x 2 คอลัมน์ (= 1.8 x 1.2 ม. เมื่อ 1 ช่อง = 0.6 ม.)
# แนวนอนจะได้จากการสลับเป็น 2 x 3 อัตโนมัติใน generate_candidates()
PANEL_SIZE = (3, 2)


# =============================================================================
# 1) Panel — ข้อมูลของแผง 1 แผง (= 1 candidate)
# =============================================================================
# frozen=True : สร้างแล้วแก้ค่าไม่ได้ -> กันบั๊กจากการแก้แผงโดยไม่ตั้งใจ
#               และทำให้ใช้ Panel เป็นสมาชิกของ set / key ของ dict ได้
@dataclass(frozen=True)
class Panel:
    r: int          # แถวของมุมบนซ้าย       ┐
    c: int          # คอลัมน์ของมุมบนซ้าย    ┘ = ตำแหน่ง j ในเปเปอร์
    h: int          # จำนวนแถวที่แผงกิน     ┐
    w: int          # จำนวนคอลัมน์ที่แผงกิน  ┘ = แนว k (3x2 ตั้ง / 2x3 นอน)
    coverage: int   # จำนวนช่อง GOOD ที่แผงครอบ = e(j,k) = คะแนนของแผงนี้

    @property
    def orientation(self) -> str:
        """แนวของแผง: สูงกว่ากว้าง = แนวตั้ง, กว้างกว่าสูง = แนวนอน"""
        return "vertical" if self.h >= self.w else "horizontal"

    # r2, c2 = "ขอบถัดจากแผง" (exclusive) แบบเดียวกับ slicing ของ Python
    # ช่องที่แผงครอบคือแถว r..r2-1 และคอลัมน์ c..c2-1
    # ใช้กับ numpy ได้ตรง ๆ เช่น roof[p.r:p.r2, p.c:p.c2]
    @property
    def r2(self) -> int:
        return self.r + self.h

    @property
    def c2(self) -> int:
        return self.c + self.w

    def cells(self) -> list[tuple[int, int]]:
        """รายการพิกัด (แถว, คอลัมน์) ของทุกช่องที่แผงนี้ครอบ (6 ช่องสำหรับแผง 3x2)"""
        return [(i, j) for i in range(self.r, self.r2) for j in range(self.c, self.c2)]


# =============================================================================
# 2) 2D prefix sum — นับจำนวนช่องในสี่เหลี่ยมใด ๆ ได้ใน O(1)
# =============================================================================
def _prefix_sum(mask: np.ndarray) -> np.ndarray:
    """
    สร้างตารางผลรวมสะสม ps จาก mask (True/False หรือ 1/0)

        ps[i][j] = ผลรวมของ mask ในสี่เหลี่ยม "i แถวแรก x j คอลัมน์แรก"

    ตัวอย่าง mask 3x4            ps (ขนาด 4x5 เพราะเติม 0 ด้านบน/ซ้าย)
        1 0 1 1                  0 0 0 0 0
        1 1 0 1        ->        0 1 1 2 3
        0 1 1 1                  0 2 3 4 6
                                 0 2 4 6 9
    """
    # ตารางขนาดใหญ่กว่า mask 1 แถว 1 คอลัมน์ แถวบนสุด/คอลัมน์ซ้ายสุดเป็น 0
    # -> แผงที่ชิดขอบบน (r=0) หรือขอบซ้าย (c=0) ใช้สูตรเดียวกันได้ ไม่ต้องมีกรณีพิเศษ
    ps = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=int)

    # cumsum(0) = สะสมลงตามแนวตั้ง (บวกลงมาในแต่ละคอลัมน์)
    # cumsum(1) = สะสมต่อตามแนวนอน (บวกไปทางขวาในแต่ละแถว)
    # ทำ 2 ครั้งต่อกัน -> แต่ละช่องเก็บผลรวมทั้งสี่เหลี่ยมจากมุมซ้ายบนมาถึงช่องนั้น
    ps[1:, 1:] = mask.astype(int).cumsum(0).cumsum(1)
    return ps


def _rect_sum(ps: np.ndarray, r: int, c: int, h: int, w: int) -> int:
    """
    ผลรวมของ mask ในสี่เหลี่ยม แถว [r, r+h) x คอลัมน์ [c, c+w) ด้วย inclusion-exclusion

        ┌─────┬─────────┐
        │  A  │    B    │      ps[r+h, c+w] = A + B + C + D   (สี่เหลี่ยมใหญ่)
        ├─────┼─────────┤      ps[r,   c+w] = A + B           (แถบด้านบน)
        │  C  │    D    │      ps[r+h, c  ] = A + C           (แถบด้านซ้าย)
        └─────┴─────────┘      ps[r,   c  ] = A               (มุมซ้ายบน)

        D = (A+B+C+D) − (A+B) − (A+C) + A
          (A ถูกลบไป 2 รอบ จึงต้องบวกคืน 1 รอบ)
    """
    return int(ps[r + h, c + w]     # สี่เหลี่ยมใหญ่ถึงมุมขวาล่างของแผง
               - ps[r, c + w]       # ลบแถบด้านบนของแผง
               - ps[r + h, c]       # ลบแถบด้านซ้ายของแผง
               + ps[r, c])          # บวกมุมซ้ายบนคืน


# =============================================================================
# 3) generate_candidates — หาทุกตำแหน่ง x ทุกแนวที่วางแผงได้ถูกกฎ
# =============================================================================
def generate_candidates(roof: np.ndarray, panel_size: tuple[int, int] = PANEL_SIZE) -> list[Panel]:
    """
    roof       : grid หลังคาจาก rooftop.py
    panel_size : (แถว, คอลัมน์) ของแผงแนวตั้ง
    คืนค่า     : list ของ Panel ที่ผ่านเงื่อนไข 1, 3, 4, 5 เรียงตาม (แถว, คอลัมน์, แนว)
    """
    rows, cols = roof.shape

    # สร้างตาราง prefix sum ไว้ 2 ชุดล่วงหน้า (ทำครั้งเดียว ใช้กับทุกแผง)
    ps_good = _prefix_sum(roof == GOOD)                              # ไว้นับ coverage
    ps_blocked = _prefix_sum((roof == OUTSIDE) | (roof == OBSTACLE))  # ไว้เช็คว่าวางได้ไหม

    # แนวที่วางได้: (3,2) แนวตั้ง และ (2,3) แนวนอน
    # ถ้าแผงเป็นสี่เหลี่ยมจัตุรัส 2 แนวจะเหมือนกัน จึงเก็บแค่แนวเดียว
    h0, w0 = panel_size
    sizes = [(h0, w0)] if h0 == w0 else [(h0, w0), (w0, h0)]

    cands: list[Panel] = []
    for r in range(rows):                 # ลองทุกแถวเป็นมุมบนซ้าย
        for c in range(cols):             # ลองทุกคอลัมน์เป็นมุมบนซ้าย
            for h, w in sizes:            # ลองทั้ง 2 แนว
                # เงื่อนไข 1: แผงต้องไม่ล้นขอบ array (ล้นด้านล่างหรือด้านขวา)
                if r + h > rows or c + w > cols:
                    continue

                # เงื่อนไข 1 + 3: ในพื้นที่แผงต้องไม่มีช่องนอกหลังคา (รอยเว้าตัว L)
                # หรือสิ่งกีดขวางเลยแม้แต่ช่องเดียว
                if _rect_sum(ps_blocked, r, c, h, w) > 0:
                    continue

                # เงื่อนไข 4: นับคะแนนเฉพาะช่องแสงดี (ช่องเงาวางทับได้แต่ไม่ได้คะแนน)
                cov = _rect_sum(ps_good, r, c, h, w)

                # เงื่อนไข 5: ตัดแผงที่อยู่ในเงาทั้งแผง เพราะวางไปก็ไม่ได้คะแนน
                if cov == 0:
                    continue

                cands.append(Panel(r, c, h, w, cov))
    return cands


# =============================================================================
# 4) candidate_stats — สรุปภาพรวมของ candidate (ไว้พิมพ์ดู / ใส่รายงาน)
# =============================================================================
def candidate_stats(cands: list[Panel]) -> str:
    n_v = sum(1 for p in cands if p.orientation == "vertical")      # จำนวนแนวตั้ง
    full = sum(1 for p in cands if p.coverage == p.h * p.w)         # รับแสงครบทั้ง 6 ช่อง
    return (f"candidates {len(cands)} (แนวตั้ง {n_v}, แนวนอน {len(cands) - n_v}) | "
            f"รับแสงเต็มแผง {full}")


# =============================================================================
# Test — รันด้วย: python3 candidates.py
# =============================================================================
if __name__ == "__main__":
    from rooftop import SHADE, generate_instance, make_L_roof, make_rect_roof, summary

    # Test 1: สี่เหลี่ยม 6x4 แสงดีทั้งหมด -> แนวตั้ง 4*3=12 + แนวนอน 5*2=10 = 22
    cands = generate_candidates(make_rect_roof(6)[:, :4])
    assert len(cands) == 22 and all(p.coverage == 6 for p in cands)
    print("Test 1 ผ่าน: หลังคา 6x4 ได้ 22 candidates")

    # Test 2: สิ่งกีดขวาง 1 ช่องตรงกลาง 6x6 -> ไม่มี candidate ไหนทับช่องนั้น
    roof = make_rect_roof(6); roof[2, 2] = OBSTACLE
    assert all((2, 2) not in p.cells() for p in generate_candidates(roof))
    print("Test 2 ผ่าน: ไม่มีแผงทับสิ่งกีดขวาง")

    # Test 3: เงาทั้งหลังคา ยกเว้น 1 ช่อง -> ทุก candidate ต้องครอบช่องนั้น coverage = 1
    roof = make_rect_roof(6); roof[:] = SHADE; roof[2, 2] = GOOD
    cands = generate_candidates(roof)
    assert len(cands) == 12 and all((2, 2) in p.cells() and p.coverage == 1 for p in cands)
    print("Test 3 ผ่าน: วางทับเงาได้แต่ไม่นับคะแนน และตัดแผงที่อยู่ในเงาทั้งแผง")

    # Test 4: หลังคาตัว L -> ไม่มีแผงล้นออกนอกหลังคา
    roof = make_L_roof(20)
    assert all(roof[i, j] != OUTSIDE for p in generate_candidates(roof) for i, j in p.cells())
    print("Test 4 ผ่าน: หลังคาตัว L ไม่มีแผงล้นออกนอกหลังคา")

    # สรุปจำนวน candidate ของหลังคาทดลองหลังที่ 1 ของแต่ละแบบ
    print()
    for code in (1, 2, 3, 4):
        roof, seed = generate_instance(code, 1)
        print(f"seed {seed}: {summary(roof)}\n    {candidate_stats(generate_candidates(roof))}")
