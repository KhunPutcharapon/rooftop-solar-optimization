"""
conflict.py — เงื่อนไขข้อ 2: แผงต้องไม่ซ้อนทับกัน

เงื่อนไขนี้เป็น "ความสัมพันธ์ระหว่างแผง 2 แผง" จึงแยกออกจาก candidates.py
(ซึ่งดูแลเงื่อนไขของแผงเดี่ยว) — ตรงกับเปเปอร์ที่แยก conflict zone ไว้ในหัวข้อ 2.4

proposal ไม่พิจารณาระบบราง จึงมีแค่กฎห้ามทับ (= no-alignment ในเปเปอร์)

ใครใช้ไฟล์นี้:
    - Greedy / SA : ใช้ build_conflicts() เพื่อรู้ทันทีว่าวางแผงหนึ่งแล้วแผงไหนวางไม่ได้อีก
    - Exact       : ใช้ cell_to_candidates() สร้าง constraint "แต่ละช่องมีแผงทับได้ไม่เกิน 1 แผง"
    - evaluate    : ใช้ overlaps() ตรวจคำตอบสุดท้าย
"""
from __future__ import annotations

from collections import defaultdict

from candidates import Panel


# =============================================================================
# 1) overlaps — แผง 2 แผงทับกันไหม
# =============================================================================
def overlaps(a: Panel, b: Panel) -> bool:
    """
    True ถ้าแผง a กับ b มีช่องร่วมกันอย่างน้อย 1 ช่อง

    คิดแยก 2 แกน: สี่เหลี่ยมสองอันทับกัน ก็ต่อเมื่อ "ช่วงแถวทับกัน" และ "ช่วงคอลัมน์ทับกัน"
    ช่วง [a.r, a.r2) กับ [b.r, b.r2) ทับกัน  <=>  a.r < b.r2 และ b.r < a.r2

        a: แถว 0..2 (r=0, r2=3)    b: แถว 3..5 (r=3, r2=6)
        a.r=0 < b.r2=6 ✓  แต่ b.r=3 < a.r2=3 ✗  -> แค่ชิดกัน ไม่ทับ

    (r2, c2 เป็นแบบ exclusive แผงที่วางชิดกันพอดีจึงไม่นับว่าทับ)
    """
    return (a.r < b.r2 and b.r < a.r2 and     # ช่วงแถวทับกัน
            a.c < b.c2 and b.c < a.c2)        # ช่วงคอลัมน์ทับกัน


# =============================================================================
# 2) cell_to_candidates — ช่องแต่ละช่องถูก candidate ตัวไหนครอบบ้าง
# =============================================================================
def cell_to_candidates(cands: list[Panel]) -> dict[tuple[int, int], list[int]]:
    """
    ช่อง (r, c) -> list ของ index candidate ทุกตัวที่ครอบช่องนั้น

    ตัวอย่าง: ถ้าช่อง (1,1) อยู่ในแผง #0, #1, #5
        idx[(1,1)] = [0, 1, 5]   -> 3 แผงนี้ทับกันเองทั้งหมด เลือกได้ไม่เกิน 1 แผง
    """
    idx: dict[tuple[int, int], list[int]] = defaultdict(list)
    for i, p in enumerate(cands):
        for cell in p.cells():
            idx[cell].append(i)
    return idx


# =============================================================================
# 3) build_conflicts — conflict zone ของแต่ละ candidate (Φ ในเปเปอร์)
# =============================================================================
def build_conflicts(cands: list[Panel]) -> list[set[int]]:
    """
    conflicts[i] = set ของ index candidate ที่ทับกับ candidate i (ไม่รวมตัวมันเอง)

    วิธีคิด: แผง 2 แผงทับกัน <=> มีช่องร่วมกันอย่างน้อย 1 ช่อง
    ดังนั้นไล่ทีละช่อง แล้วจับทุกคู่ของแผงที่ครอบช่องเดียวกันมาเป็น conflict

    เร็วกว่าการเทียบทุกคู่ด้วย overlaps() (n^2 คู่ — หลังคา 40x40 มี ~2,300 แผง
    = 2.6 ล้านคู่) เพราะเทียบเฉพาะแผงที่อยู่ใกล้กันจริง ๆ
    """
    conflicts: list[set[int]] = [set() for _ in cands]
    for members in cell_to_candidates(cands).values():
        for i in members:
            conflicts[i].update(members)     # ทุกแผงในช่องนี้ทับกันเอง
    for i, s in enumerate(conflicts):
        s.discard(i)                         # แผงไม่ได้ conflict กับตัวมันเอง
    return conflicts


def conflict_stats(conflicts: list[set[int]]) -> str:
    sizes = [len(s) for s in conflicts]
    if not sizes:
        return "ไม่มี candidate"
    return (f"conflict ต่อแผง: เฉลี่ย {sum(sizes) / len(sizes):.1f} | "
            f"น้อยสุด {min(sizes)} | มากสุด {max(sizes)}")


# =============================================================================
# Test — รันด้วย: python3 conflict.py
# =============================================================================
if __name__ == "__main__":
    import numpy as np

    from candidates import generate_candidates
    from rooftop import OBSTACLE, SHADE, generate_instance, make_rect_roof

    # Test 1: overlaps กรณีพื้นฐาน
    a = Panel(0, 0, 3, 2, 6)                      # แนวตั้ง แถว 0-2 คอลัมน์ 0-1
    assert overlaps(a, Panel(1, 1, 2, 3, 6))      # ทับมุม
    assert overlaps(a, Panel(0, 0, 2, 3, 6))      # มุมเดียวกัน คนละแนว
    assert not overlaps(a, Panel(3, 0, 3, 2, 6))  # ชิดด้านล่างพอดี
    assert not overlaps(a, Panel(0, 2, 3, 2, 6))  # ชิดด้านขวาพอดี
    assert not overlaps(a, Panel(3, 2, 2, 3, 6))  # ชิดทแยงมุม
    print("Test 1 ผ่าน: overlaps แยก 'ทับ' กับ 'ชิดกัน' ได้ถูกต้อง")

    # Test 2: overlaps ต้องสมมาตร และตรงกับการเทียบ cells() จริง
    roof = make_rect_roof(8)
    cands = generate_candidates(roof)
    for p in cands:
        for q in cands:
            truth = bool(set(p.cells()) & set(q.cells()))
            assert overlaps(p, q) == overlaps(q, p) == truth
    print(f"Test 2 ผ่าน: overlaps ตรงกับการเทียบช่องจริงทุกคู่ ({len(cands) ** 2:,} คู่)")

    # Test 3: build_conflicts ต้องตรงกับการเทียบทุกคู่ด้วย overlaps (หลังคาสุ่ม 5 หลัง)
    rng = np.random.default_rng(3)
    for t in range(5):
        roof = make_rect_roof(10)
        roof[rng.random(roof.shape) < 0.15] = SHADE
        roof[rng.random(roof.shape) < 0.05] = OBSTACLE
        cands = generate_candidates(roof)
        conf = build_conflicts(cands)
        for i, p in enumerate(cands):
            expect = {j for j, q in enumerate(cands) if j != i and overlaps(p, q)}
            assert conf[i] == expect, (t, i)
    print("Test 3 ผ่าน: build_conflicts ตรงกับการเทียบทุกคู่ (5 หลังคาสุ่ม)")

    # Test 4: แผงตั้งกลางหลังคาที่ไม่มีอะไรกีดขวาง ต้อง conflict กับ 30 แผงพอดี
    # แผงตั้ง 3x2 จะทับกับ: แผงตั้งที่เลื่อน ±2 แถว x ±1 คอลัมน์ (5x3 - ตัวเอง = 14)
    #                       + แผงนอนที่เลื่อนแถว -1..+2 x คอลัมน์ -2..+1 (4x4 = 16)  -> 30
    roof = make_rect_roof(12)
    cands = generate_candidates(roof)
    conf = build_conflicts(cands)
    i = cands.index(Panel(5, 5, 3, 2, 6))
    assert len(conf[i]) == 30, len(conf[i])
    print("Test 4 ผ่าน: แผงตั้งกลางหลังคา conflict กับ 30 แผง (ตั้ง 14 + นอน 16)")

    # สรุปของหลังคาทดลอง
    print()
    for code in (1, 2, 3, 4):
        roof, seed = generate_instance(code, 1)
        cands = generate_candidates(roof)
        print(f"seed {seed}: candidates {len(cands)} | {conflict_stats(build_conflicts(cands))}")
