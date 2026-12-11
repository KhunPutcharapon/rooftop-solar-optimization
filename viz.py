"""
viz.py — ขั้นที่ 5 Visualization (proposal ฉบับปรับปรุง)

    plot_solution(...)  : หลังคา 1 หลัง + แผงของคำตอบ 1 ชุด
    plot_compare(...)   : หลายวิธีเทียบกันในรูปเดียว
    plot_npv_curve(...) : กราฟรายได้ / ต้นทุน / NPV เทียบจำนวนแผง -> เห็นจำนวนแผงที่คุ้มที่สุด

ข้อความในภาพใช้ภาษาอังกฤษ เพราะฟอนต์เริ่มต้นของ matplotlib แสดงภาษาไทยไม่ได้

รัน test: python3 viz.py   -> บันทึกรูปตัวอย่างไว้ที่ figures/
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt       # noqa: E402
import numpy as np                    # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from candidates import Panel          # noqa: E402
from rooftop import (AC, GOOD, OBSTACLE, OUTSIDE, SHADE, STAIR, TANK, VENT,  # noqa: E402
                     setback_mask)

# =============================================================================
# 1) สีของแต่ละประเภทช่อง
# =============================================================================
_CLASSES = [
    ("outside", "#ffffff", "Outside roof"),
    ("good", "#fff3c4", "Good sunlight"),
    ("shade", "#a8a8a8", "Shade"),
    ("setback", "#e6e1d3", "Edge setback (walkway)"),
    ("stair", "#6d4c41", "Stair tower (roof access)"),
    ("tank", "#1e88e5", "Water tank"),
    ("ac", "#455a64", "AC compressor"),
    ("vent", "#212121", "Vent / dish"),
    ("panel", "#7fc4ef", "Panel (full output)"),
    ("panel_shaded", "#3d6a96", "Panel cell on shade"),
]
_IDX = {name: k for k, (name, _, _) in enumerate(_CLASSES)}
_CMAP = ListedColormap([c for _, c, _ in _CLASSES])
RAIL_COLOR = "#263238"        # ราง: เส้นเข้ม 2 เส้นต่อแถวราง
PANEL_EDGE = "#c62828"
PANEL_EDGE_SHADED = "#ff8f00"     # แผงที่โดนเงาบางส่วน -> กรอบส้ม


def _to_index(roof: np.ndarray, solution: list[Panel]) -> np.ndarray:
    idx = np.full(roof.shape, _IDX["good"])
    idx[roof == OUTSIDE] = _IDX["outside"]
    idx[setback_mask(roof) & (roof == GOOD)] = _IDX["setback"]
    idx[roof == SHADE] = _IDX["shade"]
    idx[roof == STAIR] = _IDX["stair"]
    idx[roof == TANK] = _IDX["tank"]
    idx[roof == AC] = _IDX["ac"]
    idx[(roof == VENT) | (roof == OBSTACLE)] = _IDX["vent"]
    for pn in solution:
        blk = roof[pn.r:pn.r2, pn.c:pn.c2]
        sub = idx[pn.r:pn.r2, pn.c:pn.c2]
        sub[:] = _IDX["panel"]
        sub[blk == SHADE] = _IDX["panel_shaded"]
    return idx


def _legend_handles() -> list:
    from matplotlib.lines import Line2D
    return ([Patch(facecolor=c, edgecolor="#888", label=l) for n, c, l in _CLASSES if n != "outside"]
            + [Line2D([0], [0], color=RAIL_COLOR, linewidth=2.2, label="Mounting rails (1 pair = 1 rail run)")])


def _draw_rails(ax, solution: list[Panel]) -> None:
    """วาดรางของแต่ละแถวราง: ราง 2 เส้นวิ่งตามแนวแถว ที่ 1/4 และ 3/4 ของความสูงแผง
    ยื่นเลยหัวท้ายแถวเล็กน้อย ให้เห็นว่าแผงไหนใช้รางชุดเดียวกัน"""
    from evaluate import rail_runs
    for run in rail_runs(solution):
        first, last = run[0], run[-1]
        x0, x1 = first.c - 0.15, last.c2 + 0.15
        for frac in (0.25, 0.75):
            y = first.r + first.h * frac
            ax.plot([x0, x1], [y, y], color=RAIL_COLOR, linewidth=2.2, solid_capstyle="butt", zorder=4)


# =============================================================================
# 2) plot_solution
# =============================================================================
def plot_solution(roof: np.ndarray, solution: list[Panel], title: str = "",
                  save_path: str | None = None, ax=None, show_numbers: bool = True,
                  show_legend: bool = True):
    own_fig = ax is None
    rows, cols = roof.shape
    if own_fig:
        size = max(4.0, min(10.0, cols / 4))
        fig, ax = plt.subplots(figsize=(size, size * rows / cols + 1.0))

    ax.imshow(_to_index(roof, solution), cmap=_CMAP, vmin=0, vmax=len(_CLASSES) - 1,
              extent=(0, cols, rows, 0), interpolation="nearest")
    ax.set_xticks(np.arange(0, cols + 1, 1), minor=True)
    ax.set_yticks(np.arange(0, rows + 1, 1), minor=True)
    ax.grid(which="minor", color="#d0d0d0", linewidth=0.4)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)

    _draw_rails(ax, solution)
    font = max(5, min(9, 200 // max(rows, cols)))
    for k, pn in enumerate(solution, start=1):
        ax.add_patch(Rectangle((pn.c, pn.r), pn.w, pn.h, fill=False,
                               edgecolor=PANEL_EDGE_SHADED if pn.stopped else PANEL_EDGE,
                               linewidth=1.4))
        if show_numbers:
            ax.text(pn.c + pn.w / 2, pn.r + pn.h / 2, str(k), ha="center", va="center",
                    fontsize=font, color="#0d2b52", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8))

    ax.set_xlim(0, cols)
    ax.set_ylim(rows, 0)
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=10)
    if show_legend:
        ax.legend(handles=_legend_handles(), loc="upper center", bbox_to_anchor=(0.5, -0.02),
                  ncol=3, fontsize=7, frameon=False)
    if own_fig and save_path:
        fig.tight_layout()
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return ax


# =============================================================================
# 3) plot_compare
# =============================================================================
def plot_compare(roof: np.ndarray, results: dict[str, tuple[list[Panel], str]],
                 suptitle: str = "", save_path: str | None = None) -> None:
    """results : {"Greedy": (panels, "18 panels | NPV 440,779 THB"), ...}"""
    n = len(results)
    rows, cols = roof.shape
    w = max(3.5, min(9.0, cols / 4.5))                 # หลังคาใหญ่ -> รูปใหญ่ขึ้น ตัวเลขแผงจะได้อ่านออก
    fig, axes = plt.subplots(1, n, figsize=(w * n, w * rows / cols + 1.6))
    axes = np.atleast_1d(axes)
    for ax, (name, (panels, sub)) in zip(axes, results.items()):
        plot_solution(roof, panels, title=f"{name}\n{sub}", ax=ax,
                      show_numbers=True, show_legend=False)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=4, fontsize=8, frameon=False)
    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 4) plot_npv_curve — NPV เทียบจำนวนแผง
# =============================================================================
def plot_npv_curve(curve: list[tuple[int, float, float]], prm, title: str = "",
                   save_path: str | None = None) -> None:
    """
    curve : [(n, NPV, E, R)] จาก Greedy (n = 0, 1, 2, ...) E = ไฟรวม, R = จำนวนแถวราง เมื่อวาง n แผง
    prm   : EconParams
    วาด 3 เส้น: มูลค่าปัจจุบันของรายได้ 25 ปี, ต้นทุน, NPV พร้อมจุดที่ NPV สูงสุด
    """
    from economics import breakdown   # import ตอนใช้

    ns = [c[0] for c in curve]
    parts = [breakdown(n, e, prm, r) for n, _, e, r in curve]
    rev = [d["pv_self"] + d["pv_export"] for d in parts]
    cost = [d["capex"] for d in parts]
    val = [c[1] for c in curve]
    k = int(np.argmax(val))

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ns, np.array(rev) / 1e3, color="#1e88e5", label="Revenue, PV of 25 years")
    ax.plot(ns, np.array(cost) / 1e3, color="#ef6c00", label="Cost (panels + inverter + rail runs)")
    ax.plot(ns, np.array(val) / 1e3, color="#2e7d32", linewidth=2, label="NPV")
    ax.scatter([ns[k]], [val[k] / 1e3], color="#2e7d32", zorder=5)
    ax.annotate(f"best: {ns[k]} panels\nNPV {val[k]:,.0f} THB", (ns[k], val[k] / 1e3),
                textcoords="offset points", xytext=(10, 12), fontsize=9)
    ax.axhline(0, color="#999", linewidth=0.8)
    ax.set_xlabel("Number of panels")
    ax.set_ylabel("Thousand THB")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 5) plot_summary — สรุปผลทุกหลังคา: NPV ของ Greedy เทียบ Exact และ gap
# =============================================================================
GREEDY_COLOR = "#2a78d6"     # categorical slot 1
EXACT_COLOR = "#eb6834"      # categorical slot 2


def plot_summary(rows: list[dict], title: str = "", save_path: str | None = None) -> None:
    """
    rows : แถวผลจาก experiments.py (method = greedy / exact ของแต่ละหลังคา)
    ซ้าย : NPV ของ Greedy กับ Exact แต่ละหลังคา (แท่งคู่)
    ขวา  : Greedy ห่างจาก Exact กี่ % (คนละหน่วยกับ NPV จึงแยกกราฟ ไม่ใช้แกนคู่)
    """
    roofs = []
    for r in rows:
        key = (r["shape"], r["size"], r["roof"], r["seed"])
        if key not in roofs:
            roofs.append(key)
    get = {(r["shape"], r["size"], r["roof"], r["seed"], r["method"]): r for r in rows}
    labels = [f"{s}{n} #{i} (seed {sd})" for s, n, i, sd in roofs]
    g_npv = np.array([float(get[k + ("greedy",)]["npv"]) for k in roofs]) / 1e3
    e_npv = np.array([float(get[k + ("exact",)]["npv"]) for k in roofs]) / 1e3
    g_n = [get[k + ("greedy",)]["n"] for k in roofs]
    e_n = [get[k + ("exact",)]["n"] for k in roofs]
    opt = [str(get[k + ("exact",)]["exact_optimal"]) == "True" for k in roofs]
    gap = 100 * (e_npv - g_npv) / np.maximum(np.abs(e_npv), 1e-9)

    y = np.arange(len(roofs))[::-1]
    h = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 0.62 * len(roofs) + 1.8),
                                   gridspec_kw={"width_ratios": [2.2, 1]}, sharey=True)
    ax1.barh(y + h / 2 + 0.02, g_npv, height=h, color=GREEDY_COLOR, label="Greedy")
    ax1.barh(y - h / 2 - 0.02, e_npv, height=h, color=EXACT_COLOR, label="Exact")
    for yi, gv, ev, gn, en, ok in zip(y, g_npv, e_npv, g_n, e_n, opt):
        ax1.text(gv, yi + h / 2 + 0.02, f"  {gn} panels", va="center", fontsize=8, color="#555")
        ax1.text(ev, yi - h / 2 - 0.02, f"  {en} panels" + ("" if ok else " (not optimal)"),
                 va="center", fontsize=8, color="#555")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel("NPV over 25 years (thousand THB)")
    ax1.set_xlim(0, max(e_npv.max(), g_npv.max()) * 1.22)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=9, frameon=False)
    ax1.set_title("NPV: Greedy vs Exact", fontsize=11)

    ax2.barh(y, gap, height=0.5, color=GREEDY_COLOR)
    for yi, gv in zip(y, gap):
        ax2.text(gv, yi, f" {gv:.2f}%", va="center", fontsize=9, color="#333")
    ax2.set_xlabel("Greedy below Exact (%)")
    ax2.set_xlim(0, max(gap.max() * 1.3, 1))
    ax2.grid(axis="x", alpha=0.25)
    ax2.set_title("Optimality gap of Greedy", fontsize=11)
    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    if title:
        fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6) plot_layout — รูปวางแผงของโมเดลเดียว 1 หลังคา
# =============================================================================
def plot_layout(roof: np.ndarray, panels: list[Panel], title: str, save_path: str) -> None:
    rows, cols = roof.shape
    size = max(4.5, min(9.0, cols / 4.5))
    fig, ax = plt.subplots(figsize=(size, size * rows / cols + 1.4))
    plot_solution(roof, panels, title=title, ax=ax, show_numbers=True, show_legend=False)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 7) plot_convergence — NPV ที่ดีที่สุดเทียบจำนวนรอบ ของ metaheuristic หลายรอบ (seed)
# =============================================================================
SA_COLOR = "#1baf7a"         # categorical slot 3


def plot_convergence(histories: list[list[tuple]], title: str, save_path: str,
                     refs: dict[str, float] | None = None, color: str = SA_COLOR,
                     label: str = "SA") -> None:
    """
    histories : [[(รอบ, เวลา, NPV ปัจจุบัน, NPV ดีที่สุด), ...] ต่อ 1 seed]
    refs      : เส้นอ้างอิงแนวนอน เช่น {"Greedy": 410928, "Exact (optimal)": 426088}
    วาดค่ากลาง (median) ของ NPV ที่ดีที่สุดข้าม seed และแถบ ต่ำสุด–สูงสุด
    """
    n = min(len(h) for h in histories)
    it = np.array([histories[0][k][0] for k in range(n)])
    best = np.array([[h[k][3] for k in range(n)] for h in histories]) / 1e3
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(it, best.min(0), best.max(0), color=color, alpha=0.18, linewidth=0,
                    label=f"{label}: min–max over {len(histories)} runs")
    ax.plot(it, np.median(best, 0), color=color, linewidth=2, label=f"{label}: median best-so-far")
    styles = ["--", ":", "-."]
    for k, (name, val) in enumerate((refs or {}).items()):
        ax.axhline(val / 1e3, color="#52514e", linestyle=styles[k % 3], linewidth=1.2)
        ax.text(it[-1], val / 1e3, f" {name} {val:,.0f}", va="center", fontsize=8, color="#52514e")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best NPV found (thousand THB)")
    lo = min(best.min(), min((v / 1e3 for v in (refs or {}).values()), default=best.min()))
    hi = max(best.max(), max((v / 1e3 for v in (refs or {}).values()), default=best.max()))
    pad = (hi - lo) * 0.08 or 1
    ax.set_ylim(lo - pad, hi + pad)
    ax.grid(alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, loc="center right", frameon=False)
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Test — รันด้วย: python3 viz.py
# =============================================================================
if __name__ == "__main__":
    import os

    from candidates import generate_candidates
    from conflict import build_conflicts
    from economics import PARAMS
    from evaluate import count_runs
    from rooftop import ROOF_TYPES, generate_instance
    from solvers import greedy

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(out, exist_ok=True)

    for code, (shape, n) in ROOF_TYPES.items():
        roof, seed = generate_instance(code, 1)
        cands = generate_candidates(roof)
        conf = build_conflicts(cands)
        prm = PARAMS[n]
        res = greedy.solve(roof, cands, conf, prm)
        plot_compare(roof, {
            "Empty roof": ([], f"{shape} {n}x{n}"),
            "Greedy": (res.panels, f"{len(res.panels)} panels | {count_runs(res.panels)} rail runs | "
                                   f"NPV {res.objective:,.0f} THB"),
        }, suptitle=f"Roof seed {seed}", save_path=os.path.join(out, f"greedy_{shape}{n}_seed{seed}.png"))

        # เส้น NPV: ให้ Greedy วางต่อเลยจุดหยุดปกติ เพื่อให้เห็นว่าหลังจุดสูงสุด NPV ลดลง
        long = greedy.solve(roof, cands, conf, prm, max_panels=10_000)
        plot_npv_curve(long.curve, prm, title=f"Greedy NPV vs panels | {shape} {n}x{n} seed {seed}",
                       save_path=os.path.join(out, f"npv_curve_{shape}{n}_seed{seed}.png"))

    print("บันทึกรูปไว้ที่", out)
    for f in sorted(os.listdir(out)):
        print("  ", f)
