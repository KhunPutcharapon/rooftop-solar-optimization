"""
viz.py — ขั้นที่ 5 Visualization: แสดงหลังคาแยกสีตามประเภทช่อง พร้อมตำแหน่งแผงที่วาง

    plot_solution(...) : วาดหลังคา 1 หลัง + แผงของคำตอบ 1 ชุด
    plot_compare(...)  : วางภาพหลายวิธี (เช่น Exact / Greedy / SA) เทียบกันในรูปเดียว

ข้อความในภาพใช้ภาษาอังกฤษ เพราะฟอนต์เริ่มต้นของ matplotlib แสดงภาษาไทยไม่ได้ (จะเป็นกล่อง ▯)

รัน test: python3 viz.py   -> บันทึกรูปตัวอย่างไว้ที่ figures/
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")                 # วาดลงไฟล์ได้โดยไม่ต้องเปิดหน้าต่าง (รันใน Terminal ได้)
import matplotlib.pyplot as plt       # noqa: E402
import numpy as np                    # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from candidates import Panel          # noqa: E402
from rooftop import GOOD, OBSTACLE, OUTSIDE, SHADE  # noqa: E402

# =============================================================================
# 1) สีของแต่ละประเภทช่อง
# =============================================================================
# imshow ต้องการค่า 0..5 เรียงกัน จึงแปลงค่าใน roof เป็นลำดับสีด้านล่าง
# ช่องที่มีแผงทับ แยกเป็น 2 สี เพื่อให้เห็นว่าแผงส่วนไหน "ได้คะแนน" และส่วนไหน "ไม่ได้คะแนน"
_ORDER = [OUTSIDE, SHADE, GOOD, OBSTACLE]   # ลำดับ 0-3 = ช่องที่ไม่มีแผงทับ
PANEL_ON_GOOD, PANEL_ON_SHADE = 4, 5        # ลำดับ 4-5 = ช่องที่มีแผงทับ
_COLORS = ["#ffffff",    # 0 นอกหลังคา            -> ขาว (กลืนกับพื้นหลัง)
           "#9e9e9e",    # 1 ร่มเงา (ว่าง)        -> เทา
           "#fff3c4",    # 2 รับแสงดี (ว่าง)      -> เหลืองอ่อน = แดดดีแต่ยังไม่มีแผง
           "#3b3b3b",    # 3 สิ่งกีดขวาง          -> เทาเข้ม
           "#9fd0f2",    # 4 แผงทับช่องแสงดี      -> ฟ้าอ่อน (นับคะแนน)
           "#3d6a96"]    # 5 แผงทับช่องเงา        -> ฟ้าเข้ม (ไม่นับคะแนน)
_LABELS = ["Outside roof", "Shade (empty)", "Good sunlight (empty)", "Obstacle",
           "Panel on good sunlight (counted)", "Panel on shade (not counted)"]
_CMAP = ListedColormap(_COLORS)

PANEL_EDGE = "#c62828"        # กรอบแผง: แดง


def _to_index(roof: np.ndarray, solution: list[Panel]) -> np.ndarray:
    """แปลงแต่ละช่องเป็นลำดับสี 0-5
    ช่องที่ไม่มีแผงทับ -> ตามประเภทช่อง (0-3)
    ช่องที่มีแผงทับ   -> 4 ถ้าเป็นช่องแสงดี, 5 ถ้าเป็นช่องเงา"""
    idx = np.zeros_like(roof)
    for k, v in enumerate(_ORDER):
        idx[roof == v] = k
    under = np.zeros(roof.shape, dtype=bool)          # ช่องที่มีแผงทับ
    for pn in solution:
        under[pn.r:pn.r2, pn.c:pn.c2] = True
    idx[under & (roof == GOOD)] = PANEL_ON_GOOD
    idx[under & (roof == SHADE)] = PANEL_ON_SHADE
    return idx


def _legend_handles() -> list:
    """คำอธิบายสี (ไม่แสดง "นอกหลังคา" เพราะเป็นสีขาวเหมือนพื้นหลัง)"""
    return [Patch(facecolor=c, edgecolor="#888", label=l)
            for c, l in zip(_COLORS[1:], _LABELS[1:])]


# =============================================================================
# 2) plot_solution — วาดหลังคา + แผง ลงบนแกน (ax) 1 แกน
# =============================================================================
def plot_solution(roof: np.ndarray, solution: list[Panel], title: str = "",
                  save_path: str | None = None, ax=None, show_numbers: bool = True,
                  show_legend: bool = True):
    """
    roof         : grid หลังคา
    solution     : แผงที่เลือกวาง (list[Panel])
    title        : หัวภาพ เช่น "Greedy | coverage 82.9% | 0.1 ms"
    save_path    : ถ้าใส่ -> บันทึกเป็นไฟล์ (.png) แล้วปิดภาพ
    ax           : แกนที่จะวาด (ใช้ตอนวางหลายภาพในรูปเดียว) ถ้าไม่ใส่จะสร้างใหม่
    show_numbers : แสดงหมายเลขแผง (ปิดได้ถ้าแผงเยอะจนอ่านไม่ออก)
    """
    own_fig = ax is None
    if own_fig:
        rows, cols = roof.shape
        size = max(4.0, min(10.0, cols / 4))           # ขนาดรูปตามขนาดหลังคา
        fig, ax = plt.subplots(figsize=(size, size * rows / cols + 0.8))

    rows, cols = roof.shape

    # ---- ① พื้นหลังคา: ระบายสีทีละช่องตามประเภท (ช่องใต้แผงเป็นฟ้าอ่อน / ฟ้าเข้ม)
    ax.imshow(_to_index(roof, solution), cmap=_CMAP, vmin=0, vmax=len(_COLORS) - 1,
              extent=(0, cols, rows, 0), interpolation="nearest")

    # ---- ② เส้นตาราง: 1 ช่อง = 0.6 x 0.6 ม.
    ax.set_xticks(np.arange(0, cols + 1, 1), minor=True)
    ax.set_yticks(np.arange(0, rows + 1, 1), minor=True)
    ax.grid(which="minor", color="#d0d0d0", linewidth=0.4)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)

    # ---- ③ แผง: วาดแค่กรอบแดง (สีพื้นใต้แผงระบายไว้แล้วในขั้น ①)
    #        Rectangle รับ (x, y) = (คอลัมน์, แถว) ของมุมบนซ้าย
    font = max(4, min(9, 160 // max(rows, cols)))     # ตัวเลขเล็กลงเมื่อหลังคาใหญ่
    for k, pn in enumerate(solution, start=1):
        ax.add_patch(Rectangle((pn.c, pn.r), pn.w, pn.h, fill=False,
                               edgecolor=PANEL_EDGE, linewidth=1.4))
        if show_numbers:
            ax.text(pn.c + pn.w / 2, pn.r + pn.h / 2, str(k), ha="center", va="center",
                    fontsize=font, color="#0d2b52")

    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)                               # แถว 0 อยู่บนสุด เหมือนใน array
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=10)

    # ---- ④ คำอธิบายสี
    if show_legend:
        handles = _legend_handles()
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02),
                  ncol=3, fontsize=7, frameon=False)

    # ---- ⑤ บันทึกไฟล์ (เฉพาะกรณีที่สร้างรูปเอง)
    if own_fig and save_path:
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return ax


# =============================================================================
# 3) plot_compare — หลายวิธีเทียบกันในรูปเดียว (ไว้ใส่รายงาน)
# =============================================================================
def plot_compare(roof: np.ndarray, results: dict[str, tuple[list[Panel], str]],
                 suptitle: str = "", save_path: str | None = None) -> None:
    """
    results : {"Exact": (panels, "Z=310 | 100%"), "Greedy": (panels, "Z=300 | gap 3.2%"), ...}
              ชื่อวิธี -> (แผงที่เลือก, ข้อความใต้ชื่อ)
    """
    n = len(results)
    rows, cols = roof.shape
    w = max(3.5, min(6.0, cols / 6))
    fig, axes = plt.subplots(1, n, figsize=(w * n, w * rows / cols + 1.2))
    axes = np.atleast_1d(axes)

    for ax, (name, (panels, sub)) in zip(axes, results.items()):
        plot_solution(roof, panels, title=f"{name}\n{sub}", ax=ax,
                      show_numbers=max(rows, cols) <= 20,   # หลังคา 40x40 แผงเยอะ ไม่ใส่เลข
                      show_legend=False)

    # คำอธิบายสีใต้รูป ใช้ร่วมกันทุกภาพ
    handles = _legend_handles()
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8, frameon=False)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Test — รันด้วย: python3 viz.py  (บันทึกรูปไว้ที่ figures/)
# =============================================================================
if __name__ == "__main__":
    import os

    from candidates import generate_candidates
    from conflict import build_conflicts
    from evaluate import coverage_percent
    from rooftop import generate_instance
    from solvers import greedy

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out, exist_ok=True)

    # รูปที่ 1-2: หลังคาเปล่า (ยังไม่วางแผง) แบบสี่เหลี่ยมและตัว L
    for code in (1, 2):
        roof, seed = generate_instance(code, 1)
        plot_solution(roof, [], title=f"Roof seed {seed}",
                      save_path=os.path.join(out, f"roof_seed{seed}.png"))

    # รูปที่ 3: Greedy p = 30 กับ p = 61 บนหลังคา seed 101 วางเทียบกัน
    roof, seed = generate_instance(1, 1)
    cands = generate_candidates(roof)
    conf = build_conflicts(cands)
    results = {}
    for p in (30, 61):
        r = greedy.solve(roof, cands, conf, p)
        results[f"Greedy p={p}"] = (r.panels, f"{len(r.panels)} panels | "
                                    f"coverage {coverage_percent(r.panels, roof):.1f}%")
    plot_compare(roof, results, suptitle=f"Roof seed {seed} (rect 20x20)",
                 save_path=os.path.join(out, f"greedy_seed{seed}.png"))

    # รูปที่ 4: หลังคาใหญ่ 40x40 ตัว L
    roof, seed = generate_instance(4, 1)
    cands = generate_candidates(roof)
    r = greedy.solve(roof, cands, build_conflicts(cands), 10_000)
    plot_solution(roof, r.panels, show_numbers=False,
                  title=f"Greedy seed {seed} | {len(r.panels)} panels | "
                        f"coverage {coverage_percent(r.panels, roof):.1f}%",
                  save_path=os.path.join(out, f"greedy_seed{seed}.png"))

    print("บันทึกรูปไว้ที่", out)
    for f in sorted(os.listdir(out)):
        print("  ", f)
