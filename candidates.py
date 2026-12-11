"""
candidates.py — ขั้นที่ 2 Panel Configuration & Candidate Generation (proposal ฉบับปรับปรุง)

แผงขนาดจริงแบบเดียว 4 x 2 ช่อง (2.4 x 1.2 ม., 550 W) วางได้ 2 แนว: แนวตั้ง (4x2) และแนวนอน (2x4)
แต่ละ candidate = (ตำแหน่ง j, แนว k) พร้อมไฟที่ผลิตได้ต่อปี E(j,k)

เงื่อนไขการวางที่ตรวจในไฟล์นี้:
    1. อยู่ภายในหลังคา                       -> ห้ามทับช่อง OUTSIDE / ห้ามล้น array
    3. ไม่ทับสิ่งกีดขวาง                      -> ห้ามทับช่องสิ่งกีดขวางทุกชนิด
    4. ระยะร่นจากขอบ                          -> ห้ามทับช่องที่ห่างขอบ < k ช่อง
    6. ห้ามวางแผงที่โดนเงาตั้งแต่ 50% ของแผง   -> ช่องเงาในแผงต้อง <= 3 จาก 8 ช่อง
(ข้อ 2 ห้ามซ้อนทับ อยู่ใน conflict.py  /  ข้อ 5 ทางเดิน อยู่ใน walkway.py)

ไฟที่แผงผลิตได้เมื่อโดนเงา (กฎใน proposal):
    E(j,k) = กำลังผลิตเต็ม x (1 − จำนวนแถบที่หยุด / 6)

    สมมติฐานการแบ่งแถบ: แผงมี 6 แถบเรียงตามความยาวแผง (แต่ละแถบยาว 2.4/6 = 0.4 ม.
    กว้างเต็มแผง) แถบหนึ่ง "หยุด" ถ้าช่อง grid แถวใดที่แถบนั้นพาดผ่านมีเงาอยู่
    ช่อง grid ยาว 0.6 ม. จึงพาดผ่าน 1-2 แถบ:

        แถวที่ 0 (0.0-0.6 ม.) -> แถบ 0, 1      แถวที่ 2 (1.2-1.8 ม.) -> แถบ 3, 4
        แถวที่ 1 (0.6-1.2 ม.) -> แถบ 1, 2      แถวที่ 3 (1.8-2.4 ม.) -> แถบ 4, 5
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from economics import PANEL_KWH_FULL
from rooftop import SHADE, placeable_mask

PANEL_SIZE = (4, 2)        # (ยาว, กว้าง) ในหน่วยช่อง ของแนวตั้ง
N_STRIPS = 6               # จำนวนแถบของแผง
MAX_SHADED_FRACTION = 0.5  # โดนเงาตั้งแต่ 50% ของแผง -> ห้ามวาง


def _strips_of_rows(length: int = PANEL_SIZE[0], n_strips: int = N_STRIPS) -> list[list[int]]:
    """strips[i] = แถบที่แถว i (ตามความยาวแผง) พาดผ่าน
    แถบ s ครอบช่วง [s*length/n, (s+1)*length/n), แถว i ครอบช่วง [i, i+1)"""
    out = []
    for i in range(length):
        out.append([s for s in range(n_strips)
                    if s * length / n_strips < i + 1 and (s + 1) * length / n_strips > i])
    return out


STRIPS_OF_ROW = _strips_of_rows()     # [[0, 1], [1, 2], [3, 4], [4, 5]]


# =============================================================================
# 1) Panel — ข้อมูลของแผง 1 แผง (= 1 candidate)
# =============================================================================
@dataclass(frozen=True)
class Panel:
    r: int            # แถวของมุมบนซ้าย       ┐ ตำแหน่ง j
    c: int            # คอลัมน์ของมุมบนซ้าย    ┘
    h: int            # จำนวนแถวที่แผงกิน     ┐ แนว k (4x2 ตั้ง / 2x4 นอน)
    w: int            # จำนวนคอลัมน์ที่แผงกิน  ┘
    shaded: int = 0   # จำนวนช่องเงาที่แผงทับ (0-3)
    stopped: int = 0  # จำนวนแถบที่หยุดผลิต (0-6)
    energy: float = PANEL_KWH_FULL   # E(j,k) ไฟที่ผลิตได้ต่อปี (หน่วย)

    @property
    def orientation(self) -> str:
        return "vertical" if self.h >= self.w else "horizontal"

    @property
    def r2(self) -> int:          # แถวถัดจากแผง (exclusive)
        return self.r + self.h

    @property
    def c2(self) -> int:          # คอลัมน์ถัดจากแผง (exclusive)
        return self.c + self.w

    def cells(self) -> list[tuple[int, int]]:
        return [(i, j) for i in range(self.r, self.r2) for j in range(self.c, self.c2)]


# =============================================================================
# 2) เงาบนแผง -> แถบที่หยุด -> ไฟที่ผลิตได้
# =============================================================================
def stopped_strips(shade_block: np.ndarray) -> int:
    """shade_block = mask เงาใต้แผง (ขนาด h x w) คืนจำนวนแถบที่หยุดผลิต"""
    rows = shade_block.any(axis=1) if shade_block.shape[0] >= shade_block.shape[1] \
        else shade_block.any(axis=0)                # แถวตามความยาวแผง
    stopped: set[int] = set()
    for i, has_shade in enumerate(rows):
        if has_shade:
            stopped.update(STRIPS_OF_ROW[i])
    return len(stopped)


def panel_energy(stopped: int) -> float:
    """E(j,k) = กำลังผลิตเต็ม x (1 − แถบที่หยุด / 6)"""
    return PANEL_KWH_FULL * (1 - stopped / N_STRIPS)


# =============================================================================
# 3) prefix sum — นับจำนวนช่องในสี่เหลี่ยมใด ๆ ได้ใน O(1)
# =============================================================================
def _prefix_sum(mask: np.ndarray) -> np.ndarray:
    ps = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), dtype=int)
    ps[1:, 1:] = mask.astype(int).cumsum(0).cumsum(1)
    return ps


def _rect_sum(ps: np.ndarray, r: int, c: int, h: int, w: int) -> int:
    return int(ps[r + h, c + w] - ps[r, c + w] - ps[r + h, c] + ps[r, c])


# =============================================================================
# 4) generate_candidates — ทุกตำแหน่ง x ทุกแนวที่วางแผงได้ถูกกฎ
# =============================================================================
def generate_candidates(roof: np.ndarray, panel_size: tuple[int, int] = PANEL_SIZE) -> list[Panel]:
    """คืน list ของ Panel ที่ผ่านเงื่อนไข 1, 3, 4, 6 เรียงตาม (แถว, คอลัมน์, แนว)"""
    rows, cols = roof.shape
    ps_bad = _prefix_sum(~placeable_mask(roof))      # ช่องที่ทับไม่ได้ (นอกหลังคา/สิ่งกีดขวาง/ระยะร่น)
    shade = roof == SHADE
    ps_shade = _prefix_sum(shade)

    h0, w0 = panel_size
    sizes = [(h0, w0)] if h0 == w0 else [(h0, w0), (w0, h0)]
    max_shaded = int(np.ceil(h0 * w0 * MAX_SHADED_FRACTION)) - 1   # 8 ช่อง -> เงาได้ไม่เกิน 3

    cands: list[Panel] = []
    for r in range(rows):
        for c in range(cols):
            for h, w in sizes:
                if r + h > rows or c + w > cols:                # ล้นขอบ array
                    continue
                if _rect_sum(ps_bad, r, c, h, w) > 0:           # ข้อ 1, 3, 4
                    continue
                n_shade = _rect_sum(ps_shade, r, c, h, w)
                if n_shade > max_shaded:                         # ข้อ 6
                    continue
                st = stopped_strips(shade[r:r + h, c:c + w]) if n_shade else 0
                if st >= N_STRIPS:                               # ผลิตไฟไม่ได้เลย
                    continue
                cands.append(Panel(r, c, h, w, n_shade, st, panel_energy(st)))
    return cands


def candidate_stats(cands: list[Panel]) -> str:
    n_v = sum(1 for p in cands if p.orientation == "vertical")
    full = sum(1 for p in cands if p.stopped == 0)
    return (f"candidates {len(cands)} (แนวตั้ง {n_v}, แนวนอน {len(cands) - n_v}) | "
            f"ไม่โดนเงา {full} | โดนเงาบางส่วน {len(cands) - full}")


# =============================================================================
# Test — รันด้วย: python3 candidates.py
# =============================================================================
if __name__ == "__main__":
    from rooftop import GOOD, OBSTACLE, OUTSIDE, generate_instance, make_L_roof, make_rect_roof, summary

    assert STRIPS_OF_ROW == [[0, 1], [1, 2], [3, 4], [4, 5]]

    # Test 1: หลังคา 6x4 -> วงในที่วางได้ = 4x2 -> แผงตั้ง 1 ตำแหน่งเท่านั้น (แนวนอน 2x4 ไม่พอ)
    cands = generate_candidates(make_rect_roof(6)[:, :4])
    assert cands == [Panel(1, 1, 4, 2)], cands
    print("Test 1 ผ่าน: ระยะร่นทำให้หลังคา 6x4 วางได้ 1 ตำแหน่ง")

    # Test 2: หลังคา 10x10 ไม่มีอะไร -> วงใน 8x8: ตั้ง 5x7=35 + นอน 7x5=35 = 70
    cands = generate_candidates(make_rect_roof(10))
    assert len(cands) == 70 and all(p.energy == PANEL_KWH_FULL for p in cands)
    print("Test 2 ผ่าน: หลังคา 10x10 ได้ 70 candidates ผลิตไฟเต็มทุกแผง")

    # Test 3: เงา -> แถบที่หยุด
    blk = np.zeros((4, 2), dtype=bool)
    blk[0, 0] = True
    assert stopped_strips(blk) == 2                   # แถวปลาย -> 2 แถบ
    blk[1, 1] = True
    assert stopped_strips(blk) == 3                   # แถว 0, 1 -> แถบ 0, 1, 2
    blk2 = np.zeros((2, 4), dtype=bool)
    blk2[1, 3] = True                                 # แผงนอน: คอลัมน์สุดท้าย = ปลายแผง
    assert stopped_strips(blk2) == 2
    assert abs(panel_energy(3) - PANEL_KWH_FULL / 2) < 1e-9
    print("Test 3 ผ่าน: นับแถบที่หยุดและไฟที่ผลิตได้ถูกต้อง")

    # Test 4: ห้ามวางเมื่อเงา >= 4 ช่อง, วางได้เมื่อ 3 ช่อง
    roof = make_rect_roof(6)[:, :4]
    roof[1:4, 1] = SHADE                              # 3 ช่อง
    (p,) = generate_candidates(roof)
    assert p.shaded == 3 and p.stopped == 5           # แถว 0,1,2 -> แถบ 0-4
    roof[4, 1] = SHADE                                # 4 ช่อง = 50%
    assert generate_candidates(roof) == []
    print("Test 4 ผ่าน: เงา 3 ช่องวางได้ (ผลิต 1/6), เงา 4 ช่องวางไม่ได้")

    # Test 5: ไม่ทับสิ่งกีดขวาง / นอกหลังคา / ระยะร่น
    roof = make_rect_roof(12)
    roof[5, 5] = OBSTACLE
    assert all((5, 5) not in p.cells() for p in generate_candidates(roof))
    roof = make_L_roof(20)
    pm = placeable_mask(roof)
    assert all(pm[i, j] for p in generate_candidates(roof) for i, j in p.cells())
    print("Test 5 ผ่าน: ไม่ทับสิ่งกีดขวาง นอกหลังคา และระยะร่น")

    print()
    for code in (1, 2, 3, 4):
        roof, seed = generate_instance(code, 1)
        print(f"seed {seed}: {summary(roof)}\n    {candidate_stats(generate_candidates(roof))}")
