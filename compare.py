"""
compare.py — เปรียบเทียบผลของโมเดลทีละคู่ จากไฟล์ผลที่ experiments.py เก็บไว้ (ไม่รันโมเดลใหม่)

อ่าน      results/greedy/greedy_results.csv
          results/exact/exact_results.csv
          results/sa/sa_summary.csv, results/sa/sa_runs.csv
          results/<tabu|ga|ga_ls|alns|grasp>/<model>_summary.csv, <model>_runs.csv   (ถ้ามี)
          results/<model>/figures/layout_<หลังคา>.png     (รูปวางแผงของแต่ละโมเดล)

เขียน     results/compare/
              comparison_table.csv              ตารางรวม 1 แถวต่อหลังคา ทุกโมเดล + gap + เวลา
              exact_vs_greedy/  greedy_vs_sa/  sa_vs_exact/
              greedy_vs_tabu/   tabu_vs_exact/  sa_vs_tabu/     (เมื่อมีผลของ Tabu แล้ว)
              greedy_vs_ga/ ga_vs_exact/ sa_vs_ga/ tabu_vs_ga/ ga_vs_ga_ls/ ga_ls_vs_exact/   (เมื่อมีผลของ GA)
              greedy_vs_alns/ alns_vs_exact/ sa_vs_alns/ tabu_vs_alns/ ga_vs_alns/   (เมื่อมีผลของ ALNS)
              greedy_vs_grasp/ grasp_vs_exact/ sa_vs_grasp/ tabu_vs_grasp/ grasp_vs_alns/   (เมื่อมีผลของ GRASP)
                  table.csv                     ผลของ 2 โมเดล + ส่วนต่าง NPV (%)
                  gap_to_reference.png          ห่างจากค่าอ้างอิงกี่ % (ต่ำ = ดี)
                  npv_difference.png            Greedy เทียบ Exact / SA เทียบ Greedy / SA เทียบ Exact (บวก = ดีกว่า)
                  time.png                      เวลา (สเกล log)
                  layouts/<หลังคา>.png          รูปวางแผงของ 2 โมเดลคู่กัน

ค่าอ้างอิง (reference) ของแต่ละหลังคา
    Exact พิสูจน์ได้ว่า optimal  -> NPV ของ Exact   (คำตอบที่ดีที่สุดจริง, ปกติ 20x20)
    ไม่ optimal                  -> ขอบบน (bound)   (คำตอบที่ดีที่สุดจริง ≤ ค่านี้, ปกติ 40x40)
    gap = (ค่าอ้างอิง − NPV) / ค่าอ้างอิง × 100%   ถ้าใช้ขอบบน ให้อ่านว่า "ห่างไม่เกิน"

SA / Tabu / GA / ALNS / GRASP มี 30 รอบ: ใช้ค่าเฉลี่ยเป็นค่าหลัก และแสดงค่าดีสุด/แย่สุดประกอบ
เวลา SA / Tabu / GA / ALNS / GRASP = เวลาเฉลี่ยต่อ 1 รอบ (รวม Greedy ที่ใช้สร้างคำตอบเริ่มต้น)

รัน (จากโฟลเดอร์ rooftop-solar-optimization):  python compare.py
"""
from __future__ import annotations

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join("results", "compare")
COLOR = {"greedy": "#2a78d6", "exact": "#eb6834", "sa": "#1baf7a", "tabu": "#eda100",
         "ga": "#e87ba4", "ga_ls": "#008300", "alns": "#7b5cd6", "grasp": "#8a6d3b"}
NAME = {"greedy": "Greedy", "exact": "Exact", "sa": "SA", "tabu": "Tabu", "ga": "GA", "ga_ls": "GA+LS", "alns": "ALNS", "grasp": "GRASP"}
META = ("sa", "tabu", "ga", "ga_ls", "alns", "grasp")   # metaheuristic ที่รัน 30 seed: ใช้ค่าเฉลี่ยเป็นค่าหลัก
# คู่ที่เปรียบเทียบ (โฟลเดอร์ <a>_vs_<b>) -> (โมเดลที่สนใจ, ฐาน) ของกราฟส่วนต่าง NPV (บวก = โมเดลที่สนใจดีกว่า)
# คู่ที่ยังไม่มีผลของโมเดลใดโมเดลหนึ่งจะถูกข้าม
PAIRS = {("exact", "greedy"): ("greedy", "exact"),    # Greedy เทียบ Exact
         ("greedy", "sa"): ("sa", "greedy"),          # SA เทียบ Greedy
         ("sa", "exact"): ("sa", "exact"),            # SA เทียบ Exact
         ("greedy", "tabu"): ("tabu", "greedy"),      # Tabu เทียบ Greedy
         ("tabu", "exact"): ("tabu", "exact"),        # Tabu เทียบ Exact
         ("sa", "tabu"): ("tabu", "sa"),              # Tabu เทียบ SA
         ("greedy", "ga"): ("ga", "greedy"),          # GA เทียบ Greedy
         ("ga", "exact"): ("ga", "exact"),            # GA เทียบ Exact
         ("sa", "ga"): ("ga", "sa"),                  # GA เทียบ SA
         ("tabu", "ga"): ("ga", "tabu"),              # GA เทียบ Tabu
         ("ga", "ga_ls"): ("ga_ls", "ga"),            # GA+LS เทียบ GA ล้วน
         ("ga_ls", "exact"): ("ga_ls", "exact"),      # GA+LS เทียบ Exact
         ("greedy", "alns"): ("alns", "greedy"),      # ALNS เทียบ Greedy
         ("alns", "exact"): ("alns", "exact"),        # ALNS เทียบ Exact
         ("sa", "alns"): ("alns", "sa"),              # ALNS เทียบ SA
         ("tabu", "alns"): ("alns", "tabu"),          # ALNS เทียบ Tabu
         ("ga", "alns"): ("alns", "ga"),              # ALNS เทียบ GA
         ("greedy", "grasp"): ("grasp", "greedy"),    # GRASP เทียบ Greedy
         ("grasp", "exact"): ("grasp", "exact"),      # GRASP เทียบ Exact
         ("sa", "grasp"): ("grasp", "sa"),            # GRASP เทียบ SA
         ("tabu", "grasp"): ("grasp", "tabu"),        # GRASP เทียบ Tabu
         ("grasp", "alns"): ("alns", "grasp")}        # ALNS เทียบ GRASP
DIFF = PAIRS
INK, MUTED = "#2b2a28", "#6b6a66"


# =============================================================================
# อ่านผล
# =============================================================================
def _read(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def load() -> list[dict]:
    """1 dict ต่อหลังคา: ผลของทุกโมเดล + ค่าอ้างอิง (หลังคาที่มีผล Greedy และ Exact; SA/Tabu ถ้ามี)"""
    g = {r["seed"]: r for r in _read("results/greedy/greedy_results.csv")}
    e = {r["seed"]: r for r in _read("results/exact/exact_results.csv")}
    meta = {m: {r["seed"]: r for r in _read(f"results/{m}/{m}_summary.csv")} for m in META}
    runs: dict[str, dict[str, list[float]]] = {m: {} for m in META}
    for m in META:
        for r in _read(f"results/{m}/{m}_runs.csv"):
            runs[m].setdefault(r["seed"], []).append(float(r["npv"]))

    rows = []
    for seed in sorted(set(g) & set(e), key=int):
        gr, er = g[seed], e[seed]
        optimal = str(er["optimal"]) == "True"
        e_npv = _num(er["npv"])
        bound = _num(er["bound"])
        ref, ref_kind = (e_npv, "optimal") if optimal else (bound, "upper bound")
        row = {
            "type": int(gr["type"]), "shape": gr["shape"], "size": int(gr["size"]), "roof": int(gr["roof"]),
            "seed": int(seed), "tag": gr["tag"],
            "greedy_npv": float(gr["npv"]), "greedy_n": int(gr["n"]), "greedy_rail_runs": int(gr["runs"]),
            "greedy_time_s": float(gr["time_s"]),
            "exact_npv": e_npv, "exact_n": _num(er["n"]), "exact_rail_runs": _num(er["runs"]),
            "exact_time_s": float(er["time_s"]), "exact_optimal": optimal, "exact_bound": bound,
            "ref_kind": ref_kind, "ref_npv": ref,
        }
        for m in META:
            sr = meta[m].get(seed)
            if sr is None:
                continue
            row |= {f"{m}_mean_npv": float(sr["mean_npv"]), f"{m}_best_npv": float(sr["best_npv"]),
                    f"{m}_worst_npv": float(sr["worst_npv"]), f"{m}_sd_npv": float(sr["sd_npv"]),
                    f"{m}_best_n": int(sr["best_n"]), f"{m}_best_rail_runs": int(sr["best_rail_runs"]),
                    f"{m}_time_s": float(sr["mean_time_s"]), f"{m}_runs": len(runs[m].get(seed, []))}
        if ref:
            gap = lambda v: None if v is None else 100 * (ref - v) / ref   # noqa: E731
            row |= {"greedy_gap_%": gap(row["greedy_npv"]), "exact_gap_%": gap(e_npv)}
            for m in META:
                if f"{m}_mean_npv" in row:
                    row |= {f"{m}_mean_gap_%": gap(row[f"{m}_mean_npv"]),
                            f"{m}_best_gap_%": gap(row[f"{m}_best_npv"]),
                            f"{m}_worst_gap_%": gap(row[f"{m}_worst_npv"])}
                    if optimal and runs[m].get(seed):
                        vals = runs[m][seed]
                        row[f"{m}_hit_rate_%"] = 100 * sum(v >= ref - 1 for v in vals) / len(vals)
        rows.append(row)
    return rows


def has(row: dict, m: str) -> bool:
    return f"{m}_mean_npv" in row if m in META else True


def label(row: dict) -> str:
    return f"{row['shape']}{row['size']} #{row['roof']}"


# ค่าหลักของแต่ละโมเดล (SA / Tabu ใช้ค่าเฉลี่ย 30 รอบ)
def npv_of(row, m):
    return row[f"{m}_mean_npv"] if m in META else row[f"{m}_npv"]


def gap_of(row, m):
    return row.get(f"{m}_mean_gap_%" if m in META else f"{m}_gap_%")


def time_of(row, m):
    return row[f"{m}_time_s"]


# =============================================================================
# กราฟ
# =============================================================================
def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#c9c7c1")
    ax.spines["bottom"].set_color("#c9c7c1")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color="#e6e4df", linewidth=0.8)
    ax.set_axisbelow(True)


def _size_separators(ax, rows):
    """เส้นแบ่งกลุ่ม 20x20 | 40x40 + ป้ายค่าอ้างอิง"""
    sizes = [r["size"] for r in rows]
    for k in range(1, len(rows)):
        if sizes[k] != sizes[k - 1]:
            ax.axvline(k - 0.5, color="#c9c7c1", linewidth=1, linestyle="--")
    for size in sorted(set(sizes)):
        idx = [k for k, s in enumerate(sizes) if s == size]
        kinds = {rows[k]["ref_kind"] for k in idx}
        ref = "Exact optimum" if kinds == {"optimal"} else (
            "Exact upper bound" if kinds == {"upper bound"} else "optimum / bound")
        ax.text(np.mean(idx), 1.0, f"{size}x{size}  (reference = {ref})", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8, color=MUTED)


def plot_gap(rows, a, b, path):
    x = np.arange(len(rows))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(rows) + 2), 4.6))
    for k, m in enumerate((a, b)):
        vals = np.array([gap_of(r, m) if gap_of(r, m) is not None else np.nan for r in rows])
        xs = x + (k - 0.5) * w
        bars = ax.bar(xs, vals, w - 0.04, color=COLOR[m], label=NAME[m] + (" (mean of 30 runs)" if m in META else ""),
                      zorder=2)
        tops = vals if m not in META else np.array([max(v, r.get(f"{m}_worst_gap_%") or 0) for v, r in zip(vals, rows)])
        for bar_, v, top in zip(bars, vals, tops):
            if not np.isnan(v):
                ax.text(bar_.get_x() + bar_.get_width() / 2, top, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=7, color=INK)
        if m in META:   # แถบ ดีสุด–แย่สุด ของ 30 รอบ
            lo = [r.get(f"{m}_best_gap_%") for r in rows]
            hi = [r.get(f"{m}_worst_gap_%") for r in rows]
            for xi, l_, h_ in zip(xs, lo, hi):
                if l_ is not None:
                    ax.plot([xi, xi], [l_, h_], color=INK, linewidth=1, zorder=3)
                    ax.plot([xi - 0.06, xi + 0.06], [l_, l_], color=INK, linewidth=1, zorder=3)
                    ax.plot([xi - 0.06, xi + 0.06], [h_, h_], color=INK, linewidth=1, zorder=3)
    ax.set_xticks(x, [label(r) for r in rows], fontsize=8)
    ax.set_ylabel("Gap to reference (%)  — lower is better", fontsize=9, color=INK)
    ax.set_ylim(0, max(1.0, np.nanmax([gap_of(r, m) or 0 for r in rows for m in (a, b)]
                                      + [r.get(f"{m}_worst_gap_%") or 0 for r in rows for m in (a, b) if m in META]))
                * 1.18)
    _size_separators(ax, rows)
    _style(ax)
    metas = [NAME[m] for m in (a, b) if m in META]
    note = f"{'/'.join(metas)} bar = mean of 30 runs, whisker = best–worst run. " if metas else ""
    ax.set_title(f"{NAME[a]} vs {NAME[b]}: gap to reference NPV", fontsize=11, color=INK, pad=22)
    fig.text(0.01, 0.005, note + "40x40: reference is an upper bound, so the true gap is at most this value.",
             fontsize=7, color=MUTED)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_difference(rows, b, a, path):
    """NPV ของ b เทียบฐาน a (%) : บวก = b ดีกว่า"""
    x = np.arange(len(rows))
    diff = np.array([100 * (npv_of(r, b) - npv_of(r, a)) / npv_of(r, a)
                     if npv_of(r, a) and npv_of(r, b) is not None else np.nan for r in rows])
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(rows) + 2), 4.2))
    colors = [COLOR[b] if d >= 0 else COLOR[a] for d in np.nan_to_num(diff)]
    bars = ax.bar(x, diff, 0.6, color=colors, zorder=2)
    for bar_, d in zip(bars, diff):
        if not np.isnan(d):
            ax.text(bar_.get_x() + bar_.get_width() / 2, d, f"{d:+.1f}%", ha="center",
                    va="bottom" if d >= 0 else "top", fontsize=7, color=INK)
    ax.axhline(0, color=INK, linewidth=1)
    ax.set_xticks(x, [label(r) for r in rows], fontsize=8)
    ax.set_ylabel(f"NPV of {NAME[b]} vs {NAME[a]} (%)", fontsize=9, color=INK)
    lim = np.nanmax(np.abs(diff)) * 1.25 or 1
    ax.set_ylim(-lim, lim)
    _size_separators(ax, rows)
    _style(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=COLOR[b], label=f"{NAME[b]} better"), Patch(color=COLOR[a], label=f"{NAME[a]} better")],
              fontsize=8, frameon=False, loc="lower left")
    metas = [NAME[m] for m in (a, b) if m in META]
    sa_note = f" ({' / '.join(metas)} = mean of 30 runs)" if metas else ""
    ax.set_title(f"{NAME[b]} vs {NAME[a]}: NPV difference{sa_note}", fontsize=11, color=INK, pad=22)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_time(rows, a, b, path):
    x = np.arange(len(rows))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(8, 0.9 * len(rows) + 2), 4.2))
    for k, m in enumerate((a, b)):
        vals = np.array([max(time_of(r, m), 1e-3) for r in rows])
        bars = ax.bar(x + (k - 0.5) * w, vals, w - 0.04, color=COLOR[m], zorder=2,
                      label=NAME[m] + (" (per run)" if m in META else ""))
        for bar_, v in zip(bars, vals):
            txt = f"{v:.3f}" if v < 0.1 else (f"{v:.1f}" if v < 100 else f"{v:.0f}")
            ax.text(bar_.get_x() + bar_.get_width() / 2, v * 1.08, txt, ha="center", va="bottom",
                    fontsize=7, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(x, [label(r) for r in rows], fontsize=8)
    ax.set_ylabel("Time (s, log scale)", fontsize=9, color=INK)
    ax.set_ylim(top=ax.get_ylim()[1] * 4)
    _size_separators(ax, rows)
    _style(ax)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_title(f"{NAME[a]} vs {NAME[b]}: computation time", fontsize=11, color=INK, pad=22)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def layout_pair(row, a, b, path) -> bool:
    imgs = []
    for m in (a, b):
        p = os.path.join("results", m, "figures", f"layout_{row['tag']}.png")
        if not os.path.exists(p):
            return False
        imgs.append(plt.imread(p))
    h = max(im.shape[0] for im in imgs)
    wsum = sum(im.shape[1] for im in imgs)
    fig = plt.figure(figsize=(wsum / 150, h / 150 + 0.4))
    x0 = 0.0
    for im in imgs:
        ax = fig.add_axes((x0, 0, im.shape[1] / wsum, h / (h + 60)))
        ax.imshow(im)
        ax.axis("off")
        x0 += im.shape[1] / wsum
    fig.suptitle(f"{NAME[a]} vs {NAME[b]} | {row['shape']} {row['size']}x{row['size']} roof {row['roof']} "
                 f"(seed {row['seed']})", fontsize=11, color=INK)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


# =============================================================================
# ตาราง
# =============================================================================
def _round(v, nd=3):
    return round(v, nd) if isinstance(v, float) else v


def write_table(rows, path, cols=None):
    cols = cols or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _round(r.get(k, "")) for k in cols})


def pair_rows(rows, a, b):
    out = []
    for r in rows:
        d = {k: r[k] for k in ("shape", "size", "roof", "seed", "ref_kind", "ref_npv")}
        for m in (a, b):
            d[f"{m}_npv"] = npv_of(r, m)
            d[f"{m}_gap_%"] = gap_of(r, m)
            d[f"{m}_time_s"] = time_of(r, m)
            if m in META:
                d |= {f"{m}_best_npv": r[f"{m}_best_npv"], f"{m}_sd_npv": r[f"{m}_sd_npv"]}
                if f"{m}_hit_rate_%" in r:
                    d[f"{m}_hit_rate_%"] = r[f"{m}_hit_rate_%"]
            else:
                d[f"{m}_n"] = r[f"{m}_n"]
                d[f"{m}_rail_runs"] = r[f"{m}_rail_runs"]
        m, base = DIFF[(a, b)]
        d[f"{m}_vs_{base}_npv_%"] = 100 * (npv_of(r, m) - npv_of(r, base)) / npv_of(r, base)
        d["winner"] = NAME[b] if npv_of(r, b) > npv_of(r, a) + 0.5 else (
            NAME[a] if npv_of(r, a) > npv_of(r, b) + 0.5 else "tie")
        out.append(d)
    return out


# =============================================================================
if __name__ == "__main__":
    rows = load()
    if not rows:
        raise SystemExit("ไม่พบผลของ greedy / exact — รัน experiments.py ก่อน")
    os.makedirs(OUT, exist_ok=True)
    write_table(rows, os.path.join(OUT, "comparison_table.csv"))
    print(f"หลังคาที่มีผลครบ: {len(rows)} หลัง -> {OUT}/comparison_table.csv\n")

    for a, b in PAIRS:
        rows_all = rows
        rows = [r for r in rows_all if has(r, a) and has(r, b)]
        if not rows:
            print(f"== {NAME[a]} vs {NAME[b]} ==  ข้าม (ยังไม่มีผลของ {NAME[a] if not has(rows_all[0], a) else NAME[b]})\n")
            rows = rows_all
            continue
        folder = os.path.join(OUT, f"{a}_vs_{b}")
        os.makedirs(os.path.join(folder, "layouts"), exist_ok=True)
        pr = pair_rows(rows, a, b)
        write_table(pr, os.path.join(folder, "table.csv"))
        plot_gap(rows, a, b, os.path.join(folder, "gap_to_reference.png"))
        plot_difference(rows, *DIFF[(a, b)], os.path.join(folder, "npv_difference.png"))
        plot_time(rows, a, b, os.path.join(folder, "time.png"))
        n_lay = sum(layout_pair(r, a, b, os.path.join(folder, "layouts", f"{r['tag']}.png")) for r in rows)

        wins = {w: sum(p["winner"] == w for p in pr) for w in (NAME[a], NAME[b], "tie")}
        print(f"== {NAME[a]} vs {NAME[b]} ==  ชนะ: {NAME[a]} {wins[NAME[a]]} | {NAME[b]} {wins[NAME[b]]} | "
              f"เสมอ {wins['tie']}   (รูปวางแผงคู่ {n_lay} หลัง)")
        for p, r in zip(pr, rows):
            ga, gb = gap_of(r, a), gap_of(r, b)
            print(f"  {label(r):<10} {NAME[a]:>6} {npv_of(r, a):>12,.0f} (gap {ga:5.2f}%)  "
                  f"{NAME[b]:>6} {npv_of(r, b):>12,.0f} (gap {gb:5.2f}%)  "
                  f"-> {NAME[DIFF[(a, b)][0]]} {p['{}_vs_{}_npv_%'.format(*DIFF[(a, b)])]:+.2f}%  [{r['ref_kind']}]")
        print()
        rows = rows_all
