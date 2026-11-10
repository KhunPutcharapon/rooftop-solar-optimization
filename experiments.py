"""
experiments.py — ขั้นที่ 6 Experiment and Analysis (ตัวคุมการทดลองทั้งหมด)

เรียกใช้ทุกไฟล์ที่เขียนมา วนให้ครบทุกกรณีตาม proposal แล้วเก็บผลลง CSV

กรณีทดลอง:
    หลังคา 4 แบบ (สี่เหลี่ยม/ตัว L x 20x20/40x40) x แบบละ 3 หลัง = 12 หลัง
    x p 2 ค่า (50% และ 100% ของ p_max)                         = 24 กรณี

ทุกกรณี:
    1. สร้างหลังคาจาก seed -> candidates -> conflicts
    2. Exact.max_panels  -> p_max  แล้วตั้ง p = floor(p_max/2) และ p_max
    3. Exact.solve       -> Z* (ค่าอ้างอิง)
    4. Greedy.solve      -> Z
    5. ตรวจทุกคำตอบด้วย evaluate.is_feasible แล้วบันทึก Coverage, Time, Gap ลง CSV

รัน (จากโฟลเดอร์ rooftop-solar-optimization):
    python3 experiments.py                      # ทุกกรณี
    python3 experiments.py --types 1 2          # เฉพาะหลังคา 20x20
    python3 experiments.py --time-limit 600     # ให้ Exact ใช้เวลาได้นานขึ้น
"""
from __future__ import annotations

import argparse
import csv
import os
import time

from candidates import generate_candidates        # ขั้นที่ 2: 1 แผงวางตรงไหนได้บ้าง
from conflict import build_conflicts              # เงื่อนไขข้อ 2: แผงไหนวางพร้อมกันไม่ได้
from evaluate import report                       # กรรมการ: ตรวจคำตอบ + Coverage / Gap
from rooftop import ROOF_TYPES, generate_instance  # ขั้นที่ 1: สร้างหลังคาจาก seed
from solvers import exact, greedy                 # โมเดลที่จะเปรียบเทียบ
from tables import make_tables                    # แปลงผลดิบเป็นตารางอ่านง่าย


# =============================================================================
# 1) ค่าตั้งต้นของการทดลอง (มาจาก proposal — อยากเปลี่ยนการทดลองให้แก้ที่นี่ที่เดียว)
# =============================================================================
ROOFS_PER_TYPE = 3                        # หลังคาแบบละ 3 หลัง (seed x01, x02, x03)
P_LEVELS = {"50%": 0.5, "100%": 1.0}      # จำนวนแผง p = 50% และ 100% ของ p_max

# หัวตารางของไฟล์ CSV (1 แถว = ผลของ 1 วิธี ใน 1 กรณี)
CSV_COLUMNS = [
    "type", "shape", "size", "roof", "seed",   # หลังคาหลังไหน
    "p_level", "p", "p_max", "total_good",     # ค่า p และจำนวนช่องแสงดีทั้งหมด
    "method",                                  # วิธีที่ใช้ (exact / greedy)
    "n_panels", "Z", "coverage_%",             # ผลลัพธ์ -> เกณฑ์ประเมินข้อ 1
    "Z*", "gap_%",                             # เทียบกับ Exact -> เกณฑ์ประเมินข้อ 3
    "time_s",                                  # เวลา -> เกณฑ์ประเมินข้อ 2
    "exact_optimal",                           # Exact พิสูจน์ได้ไหมว่า Z* ดีที่สุดจริง
]


# =============================================================================
# 2) run — ฟังก์ชันหลัก: วนทุกกรณีทดลอง
# =============================================================================
def run(types: list[int], time_limit: float, out_path: str,
        fig_dir: str | None = None) -> list[dict]:
    """
    types      : รหัสแบบหลังคาที่จะรัน (1-4 ดู rooftop.ROOF_TYPES)
    time_limit : เวลาสูงสุดที่ Exact ใช้ได้ต่อครั้ง (วินาที)
    out_path   : ไฟล์ CSV ที่จะบันทึกผล
    fig_dir    : โฟลเดอร์บันทึกรูปเทียบ Exact / Greedy ของทุกกรณี (None = ไม่วาด)
    คืนค่า     : list ของแถวผลลัพธ์ทั้งหมด
    """
    rows: list[dict] = []
    t_all = time.perf_counter()

    for code in types:                                   # ชั้นที่ 1: แบบหลังคา
        shape, n = ROOF_TYPES[code]
        for idx in range(1, ROOFS_PER_TYPE + 1):         # ชั้นที่ 2: หลังที่ 1-3

            # ---- ① เตรียมโจทย์ (ทำครั้งเดียวต่อหลังคา ใช้ร่วมกันทุก p และทุกวิธี)
            roof, seed = generate_instance(code, idx)    # seed = รหัสแบบ x 100 + ลำดับ
            cands = generate_candidates(roof)            # ตำแหน่งที่วางได้ทั้งหมด
            conflicts = build_conflicts(cands)           # ใช้กับ Greedy

            # ---- ② หา p_max = จำนวนแผงสูงสุดที่วางได้โดยไม่ทับกัน (ต้องรู้ก่อนถึงจะตั้ง p ได้)
            pm = exact.max_panels(roof, cands, time_limit=time_limit)
            if not pm.optimal:                           # หมดเวลาก่อนพิสูจน์ได้ -> เตือนไว้
                print(f"  ! seed {seed}: p_max ยังไม่ optimal (ได้ {pm.objective}, bound {pm.bound})")
            p_max = pm.objective

            for level, frac in P_LEVELS.items():         # ชั้นที่ 3: p = 50% / 100%
                p = int(p_max * frac)                    # int() = ปัดลง (floor) เช่น 61 x 0.5 -> 30

                # ข้อมูลของกรณีนี้ ใส่ซ้ำในทุกแถวของทุกวิธี
                base = {"type": code, "shape": shape, "size": n, "roof": idx, "seed": seed,
                        "p_level": level, "p": p, "p_max": p_max}

                # ---- ③ Exact -> Z* (คำตอบที่ดีที่สุดจริง ใช้เป็นค่าอ้างอิงของ Gap)
                ex = exact.solve(roof, cands, p, time_limit=time_limit)
                z_star = ex.objective
                rows.append(_row(base, "exact", ex, roof, p, z_star, ex.optimal))

                # ---- ④ Greedy (ไม่มีความสุ่ม รันครั้งเดียวพอ)
                gr = greedy.solve(roof, cands, conflicts, p)
                rows.append(_row(base, "greedy", gr, roof, p, z_star, ex.optimal))

                # ---- ⑤ พิมพ์ความคืบหน้า + บันทึก CSV ทุกกรณี (กดหยุดกลางทางผลก็ไม่หาย)
                _print_case(base, rows[-2:])
                _write_csv(rows, out_path)

                # ---- ⑥ รูปเทียบ Exact / Greedy บนหลังคาเดียวกัน (แบบ Fig. 7 ในเปเปอร์)
                if fig_dir:
                    _save_figure(fig_dir, base, roof, {"Exact": (ex, rows[-2]),
                                                       "Greedy": (gr, rows[-1])})

    print(f"\nเสร็จทั้งหมดใน {time.perf_counter() - t_all:.1f} s -> {out_path}")
    return rows


# =============================================================================
# 3) _row — ส่งคำตอบให้ evaluate ตรวจ แล้วจัดเป็น 1 แถวของตาราง
# =============================================================================
def _row(base: dict, method: str, res, roof, p: int, z_star: int,
         exact_optimal: bool) -> dict:
    """
    base          : ข้อมูลของกรณี (หลังคา, seed, p ...)
    method        : "exact" / "greedy"
    res           : SolveResult ที่โมเดลคืนมา
    z_star        : Z* จาก Exact
    exact_optimal : Exact พิสูจน์ได้ไหมว่า Z* ดีที่สุดจริง (ถ้าไม่ Gap เป็นแค่ค่าประมาณ)
    """
    # ให้ evaluate ตรวจจากหลังคาจริง ไม่เชื่อค่าที่โมเดลส่งมา
    info = report(res.panels, roof, p, z_star=z_star, time_s=res.time_s)

    # คำตอบผิดกฎ = โมเดลมีบั๊ก ต้องหยุดทันที ก่อนตัวเลขผิดจะหลุดเข้ารายงาน
    if not info["feasible"]:
        raise RuntimeError(f"{method} seed {base['seed']} p={p}: {info['reason']}")

    # รวม base + ผลลัพธ์ เป็น 1 แถวตาม CSV_COLUMNS
    return {**base, "total_good": info["total_good"], "method": method,
            "n_panels": info["n_panels"], "Z": info["Z"], "coverage_%": info["coverage_%"],
            "Z*": z_star, "gap_%": info["gap_%"], "time_s": info["time_s"],
            "exact_optimal": exact_optimal}


# =============================================================================
# 4) _save_figure — วาดรูปเทียบทุกวิธีของ 1 กรณี (ใช้ viz.plot_compare)
# =============================================================================
def _save_figure(fig_dir: str, base: dict, roof, results: dict) -> None:
    """results = {"Exact": (SolveResult, แถวผล), "Greedy": (...)}
    บันทึกเป็น figures/experiments/rect20_1_p30.png เป็นต้น"""
    from viz import plot_compare                   # import ตอนใช้ -> รันโดยไม่วาดรูปได้แม้ไม่มี matplotlib

    os.makedirs(fig_dir, exist_ok=True)
    panels = {}
    for name, (res, row) in results.items():
        sub = f"{row['n_panels']} panels | coverage {row['coverage_%']:.1f}%"
        if name != "Exact":
            sub += f" | gap {row['gap_%']:.2f}%"
        panels[name] = (res.panels, sub)
    title = (f"{base['shape']} {base['size']}x{base['size']} | roof {base['roof']} "
             f"(seed {base['seed']}) | p = {base['p']} ({base['p_level']} of p_max {base['p_max']})")
    name = f"{base['shape']}{base['size']}_{base['roof']}_p{base['p']}.png"
    plot_compare(roof, panels, suptitle=title, save_path=os.path.join(fig_dir, name))


# =============================================================================
# 4.1) _print_case / _write_csv — แสดงผลระหว่างรัน และบันทึกลงไฟล์
# =============================================================================
def _print_case(base: dict, rows: list[dict]) -> None:
    """พิมพ์ผล 1 กรณีเป็น 1 บรรทัด เช่น
    rect20 หลัง 1 seed 101 p= 30 ( 50%) | exact: Z=... | greedy: Z=..."""
    head = (f"{base['shape']}{base['size']:<3} หลัง {base['roof']} seed {base['seed']} "
            f"p={base['p']:3d} ({base['p_level']:>4})")
    parts = [f"{r['method']}: Z={r['Z']:4d} cov={r['coverage_%']:5.1f}% "
             f"gap={r['gap_%']:5.2f}% t={r['time_s']:.3f}s" for r in rows]
    print(head + " | " + " | ".join(parts))


def _write_csv(rows: list[dict], path: str) -> None:
    """เขียนทุกแถวลง CSV ใหม่ทั้งไฟล์ (เปิดได้ด้วย Excel / Google Sheets)
    สร้างโฟลเดอร์ results/ ให้อัตโนมัติถ้ายังไม่มี"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        w.writerows(rows)


# =============================================================================
# 5) จุดเริ่มโปรแกรม — อ่านตัวเลือกจาก command line แล้วรัน
# =============================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--types", type=int, nargs="+", default=list(ROOF_TYPES),
                    help="รหัสแบบหลังคาที่จะรัน (1-4) ค่าเริ่มต้น = ทุกแบบ")
    ap.add_argument("--time-limit", type=float, default=300.0,
                    help="เวลาสูงสุดของ Exact ต่อครั้ง (วินาที)")
    ap.add_argument("--out", default=os.path.join("results", "exact_greedy.csv"),
                    help="ไฟล์ CSV ที่จะบันทึกผล")
    ap.add_argument("--no-figures", action="store_true",
                    help="ไม่ต้องวาดรูป (รันเร็วขึ้น)")
    args = ap.parse_args()

    fig_dir = None if args.no_figures else os.path.join("figures", "experiments")
    if fig_dir:                                  # ไม่มี matplotlib -> เตือนแล้วรันต่อโดยไม่วาดรูป
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            print("! ไม่พบ matplotlib -> ข้ามการวาดรูป "
                  "(ติดตั้งด้วย: python3 -m pip install matplotlib)")
            fig_dir = None
    run(args.types, args.time_limit, args.out, fig_dir)
    make_tables(args.out)        # สร้างตารางอ่านง่าย (tables.py)
