"""
walkway.py — เงื่อนไขการวางข้อ 5: ทางเดินซ่อมบำรุง

    ทุกแผงต้องมีอย่างน้อย 1 ด้านติดกับช่องว่างที่เดินมาจากทางขึ้นหลังคาได้

ช่องที่ "เดินได้"   = อยู่บนหลังคา + ไม่ใช่สิ่งกีดขวาง + ไม่มีแผงทับ (ช่องเงาเดินได้)
ทางขึ้นหลังคา      = ขอบหลังคา (ช่องที่ห่างขอบ 0 ช่อง) และช่องที่ติดป้อมบันได
ตรวจด้วย BFS: เริ่มจากทางขึ้นทุกจุดพร้อมกัน เดินผ่านเฉพาะช่องที่เดินได้
แล้วดูว่าทุกแผงมีช่องข้าง ๆ (นอกกรอบแผง 1 ช่อง ทั้ง 4 ด้าน) ที่ BFS ไปถึงหรือไม่

เพราะช่องในระยะร่น (ห่างขอบ < k) วางแผงไม่ได้ ช่องเหล่านี้จึงเป็นทางเดินรอบหลังคาเสมอ
(ยกเว้นตรงที่มีสิ่งกีดขวางวางอยู่)

ใครใช้ไฟล์นี้:
    - evaluate.is_feasible : ตรวจคำตอบสุดท้าย
    - solvers ทุกตัว        : ใช้ WalkwayChecker ตรวจระหว่างค้นหา (สร้างครั้งเดียวต่อหลังคา)
"""
from __future__ import annotations

from collections import deque

import numpy as np
from scipy import ndimage

from rooftop import STAIR, edge_distance, is_obstacle, on_roof

_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def _sources(roof: np.ndarray) -> np.ndarray:
    """mask ของ "ทางขึ้นหลังคา": ช่องบนขอบหลังคา + ช่องที่ติดป้อมบันได (ยังไม่สนใจแผง)"""
    src = on_roof(roof) & (edge_distance(roof) == 0)
    stair = roof == STAIR
    near = np.zeros(roof.shape, dtype=bool)
    near[1:, :] |= stair[:-1, :]
    near[:-1, :] |= stair[1:, :]
    near[:, 1:] |= stair[:, :-1]
    near[:, :-1] |= stair[:, 1:]
    return src | near


def reachable_cells(roof: np.ndarray, occupied: np.ndarray) -> np.ndarray:
    """True = ช่องที่เดินไปถึงได้จากทางขึ้นหลังคา เมื่อช่องใน occupied มีแผงทับอยู่"""
    return WalkwayChecker(roof).reachable(occupied)


def occupied_mask(shape: tuple[int, int], panels) -> np.ndarray:
    """mask ของช่องที่แผงทับ"""
    occ = np.zeros(shape, dtype=bool)
    for p in panels:
        occ[p.r:p.r2, p.c:p.c2] = True
    return occ


class WalkwayChecker:
    """เตรียมข้อมูลของหลังคาไว้ครั้งเดียว แล้วตรวจคำตอบได้หลายครั้ง (เร็วกว่าเรียกฟังก์ชันใหม่ทุกครั้ง)"""

    def __init__(self, roof: np.ndarray):
        self.roof = roof
        self.shape = roof.shape
        self.walkable = on_roof(roof) & ~is_obstacle(roof)      # ก่อนวางแผง
        self.sources = _sources(roof) & self.walkable

    # -------------------------------------------------------------------------
    def reachable(self, occupied: np.ndarray) -> np.ndarray:
        """ช่องที่เดินถึงได้จากทางขึ้น ผ่านช่องที่เดินได้และไม่มีแผง
        ผลเหมือน BFS จากทางขึ้นทุกจุด แต่ใช้ connected-component labeling (scipy) ซึ่งเร็วกว่ามาก:
        แบ่งช่องว่างเป็นกลุ่มที่ต่อกัน (4 ทิศ) แล้วเลือกกลุ่มที่มีทางขึ้นอยู่"""
        free = self.walkable & ~occupied
        labels, _ = ndimage.label(free)
        hit = np.unique(labels[self.sources & free])
        return np.isin(labels, hit[hit > 0])

    def reachable_bfs(self, occupied: np.ndarray) -> np.ndarray:
        """BFS แบบตรงไปตรงมา (ไว้ใช้ตรวจว่า reachable() ให้ผลเหมือนกัน)"""
        free = self.walkable & ~occupied
        reach = self.sources & free
        q = deque(map(tuple, np.argwhere(reach)))
        rows, cols = self.shape
        while q:
            r, c = q.popleft()
            for dr, dc in _STEPS:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and free[nr, nc] and not reach[nr, nc]:
                    reach[nr, nc] = True
                    q.append((nr, nc))
        return reach

    # -------------------------------------------------------------------------
    def panel_has_access(self, p, reach: np.ndarray) -> bool:
        """แผง p มีช่องข้าง ๆ (ด้านบน/ล่าง/ซ้าย/ขวา) ที่ reach ไปถึงอย่างน้อย 1 ช่องไหม"""
        rows, cols = self.shape
        if p.r > 0 and reach[p.r - 1, p.c:p.c2].any():
            return True
        if p.r2 < rows and reach[p.r2, p.c:p.c2].any():
            return True
        if p.c > 0 and reach[p.r:p.r2, p.c - 1].any():
            return True
        if p.c2 < cols and reach[p.r:p.r2, p.c2].any():
            return True
        return False

    # -------------------------------------------------------------------------
    def check(self, panels, occupied: np.ndarray | None = None) -> tuple[bool, int]:
        """คืน (True, -1) ถ้าทุกแผงเดินถึงได้ หรือ (False, index ของแผงแรกที่เดินถึงไม่ได้)"""
        if occupied is None:
            occupied = occupied_mask(self.shape, panels)
        reach = self.reachable(occupied)
        for i, p in enumerate(panels):
            if not self.panel_has_access(p, reach):
                return False, i
        return True, -1


# =============================================================================
# Test — รันด้วย: python3 walkway.py
# =============================================================================
if __name__ == "__main__":
    from dataclasses import dataclass

    from rooftop import OBSTACLE, make_rect_roof

    @dataclass
    class P:                       # แผงจำลองสำหรับ test (มีแค่พิกัด)
        r: int
        c: int
        h: int
        w: int

        @property
        def r2(self):
            return self.r + self.h

        @property
        def c2(self):
            return self.c + self.w

    # Test 1: หลังคา 8x8 แผงเดียวกลางหลังคา -> เดินถึงได้
    roof = make_rect_roof(8)
    wc = WalkwayChecker(roof)
    assert wc.check([P(2, 2, 4, 2)])[0]
    print("Test 1 ผ่าน: แผงเดียวเดินถึงได้")

    # Test 2: ปูแผงเต็มวงใน -> แผงแถวกลางถูกล้อมทุกด้าน เดินถึงไม่ได้
    # หลังคา 14x14, วงใน 1..12 วางได้ (k=1) -> แผง 4x2 สามแถว (แถว 1, 5, 9) x 6 คอลัมน์
    roof = make_rect_roof(14)
    panels = [P(r, c, 4, 2) for r in (1, 5, 9) for c in range(1, 13, 2)]
    ok, bad = WalkwayChecker(roof).check(panels)
    assert not ok and panels[bad].r == 5 and 3 <= panels[bad].c <= 9
    print(f"Test 2 ผ่าน: ปูเต็มวงในแล้วแผงแถวกลางเดินถึงไม่ได้ (แผง #{bad})")

    # Test 3: เว้นทางเดินแนวนอน 1 แถว (แถว 5) -> ทุกแผงเดินถึงได้
    panels = [P(r, c, 4, 2) for r in (1, 6) for c in range(1, 13, 2)]
    assert WalkwayChecker(roof).check(panels)[0]
    print("Test 3 ผ่าน: เว้นทางเดิน 1 แถวแล้วทุกแผงเดินถึงได้")

    # Test 4: สิ่งกีดขวางปิดทางเดินรอบแผงหมด -> เดินถึงไม่ได้
    roof = make_rect_roof(8)
    roof[1:7, 1] = OBSTACLE
    roof[1:7, 4] = OBSTACLE
    roof[1, 1:5] = OBSTACLE
    roof[6, 1:5] = OBSTACLE
    assert not WalkwayChecker(roof).check([P(2, 2, 4, 2)])[0]
    print("Test 4 ผ่าน: สิ่งกีดขวางล้อมแผงไว้ -> ไม่ผ่าน")
