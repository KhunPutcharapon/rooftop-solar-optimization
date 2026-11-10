"""
tables.py — แปลงผลดิบ (results/exact_greedy.csv) เป็นตารางที่อ่านง่าย

ผลดิบเก็บ 1 แถว = 1 วิธีใน 1 กรณี (เหมาะกับการเก็บข้อมูล แต่อ่านยาก)
ไฟล์นี้จัดใหม่เป็น 2 ตาราง:

    1. results/table_by_case.csv  — 1 แถว = 1 กรณี (24 แถว) วาง Exact / Greedy ข้างกัน
    2. results/table_summary.csv  — 1 แถว = แบบหลังคา x p (8 แถว) เฉลี่ย 3 หลัง (ไว้ใส่รายงาน)

พร้อมพิมพ์ตารางสรุปขึ้นจอ

รัน: python3 tables.py                          (ใช้ results/exact_greedy.csv)
     python3 tables.py results/อีกไฟล์.csv
"""
from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict
from statistics import mean

METHOD_ORDER = ["exact", "greedy"]                       # ลำดับคอลัมน์ในตาราง
METHOD_NAME = {"exact": "Exact", "greedy": "Greedy"}
ROOF_NAME = {"rect": "Rect", "L": "L-shape"}


# =============================================================================
# 1) อ่าน CSV ดิบ แล้วแปลงตัวเลขจากข้อความเป็น int / float
# =============================================================================
def load_rows(path: str) -> list[dict]:
    ints = ["type", "size", "roof", "seed", "p", "p_max", "total_good", "n_panels", "Z", "Z*"]
    floats = ["coverage_%", "gap_%", "time_s"]
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ints:
                r[k] = int(r[k])
            for k in floats:
                r[k] = float(r[k])
            rows.append(r)
    return rows


def _roof_label(r: dict) -> str:
    return f"{ROOF_NAME.get(r['shape'], r['shape'])} {r['size']}x{r['size']}"   # เช่น "Rect 20x20"


# =============================================================================
# 2) ตารางที่ 1: 1 แถว = 1 กรณี (หลังคา 1 หลัง x p 1 ค่า)
# =============================================================================
def table_by_case(rows: list[dict]) -> tuple[list[str], list[list]]:
    # จัดกลุ่ม: กรณี -> วิธี -> แถวผล
    cases: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["type"], r["roof"], r["p_level"])
        cases[key][r["method"]].append(r)
    methods = [m for m in METHOD_ORDER if any(m in v for v in cases.values())]

    # หัวตาราง
    header = ["Roof", "Roof #", "Seed", "p level", "p", "p_max", "Good cells"]
    for m in methods:
        n = METHOD_NAME[m]
        if m == "exact":
            header += [f"{n} panels", f"{n} Z*", f"{n} coverage %", f"{n} time s"]
        else:
            header += [f"{n} panels", f"{n} Z", f"{n} coverage %", f"{n} gap %", f"{n} time s"]

    # แต่ละแถว
    body = []
    for key in sorted(cases, key=lambda k: (k[0], k[1], k[2] != "50%")):
        by_m = cases[key]
        any_r = next(iter(by_m.values()))[0]
        line = [_roof_label(any_r), any_r["roof"], any_r["seed"], any_r["p_level"],
                any_r["p"], any_r["p_max"], any_r["total_good"]]
        for m in methods:
            rs = by_m.get(m, [])
            if not rs:                                   # วิธีนี้ยังไม่ได้รันกรณีนี้
                line += [""] * (4 if m == "exact" else 5)
                continue
            if m == "exact":
                r = rs[0]
                line += [r["n_panels"], r["Z"], r["coverage_%"], round(r["time_s"], 3)]
            else:
                r = rs[0]
                line += [r["n_panels"], r["Z"], r["coverage_%"], r["gap_%"], round(r["time_s"], 4)]
        body.append(line)
    return header, body


# =============================================================================
# 3) ตารางที่ 2: สรุปเฉลี่ย 3 หลัง ต่อ แบบหลังคา x p
# =============================================================================
def table_summary(rows: list[dict]) -> tuple[list[str], list[list]]:
    groups: dict[tuple, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r["type"], r["p_level"])][r["method"]].append(r)
    methods = [m for m in METHOD_ORDER if any(m in v for v in groups.values())]

    header = ["Roof", "p level"]
    for m in methods:
        n = METHOD_NAME[m]
        if m == "exact":
            header += [f"{n} coverage %", f"{n} time s"]
        else:
            header += [f"{n} coverage %", f"{n} gap % mean", f"{n} gap % max", f"{n} time s"]

    body = []
    for (t, level) in sorted(groups, key=lambda k: (k[0], k[1] != "50%")):
        by_m = groups[(t, level)]
        any_r = next(iter(by_m.values()))[0]
        line = [_roof_label(any_r), level]
        for m in methods:
            rs = by_m.get(m, [])
            if not rs:
                line += [""] * (2 if m == "exact" else 4)
                continue
            cov = round(mean(r["coverage_%"] for r in rs), 2)
            tm = round(mean(r["time_s"] for r in rs), 4)
            if m == "exact":
                line += [cov, tm]
            else:
                line += [cov, round(mean(r["gap_%"] for r in rs), 2),
                         round(max(r["gap_%"] for r in rs), 2), tm]
        body.append(line)
    return header, body


# =============================================================================
# 4) บันทึก / พิมพ์
# =============================================================================
def write_table(path: str, header: list[str], body: list[list]) -> None:
    # utf-8-sig (มี BOM) -> Excel บน Mac / Windows อ่านภาษาไทยและอักขระพิเศษได้ถูก
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(body)


def print_table(header: list[str], body: list[list], title: str = "") -> None:
    """พิมพ์ตารางจัดคอลัมน์ให้ตรงกัน"""
    cells = [header] + [["" if v == "" else str(v) for v in row] for row in body]
    widths = [max(len(row[i]) for row in cells) for i in range(len(header))]
    if title:
        print(f"\n{title}")
    line = "  " + " | ".join(h.ljust(w) for h, w in zip(header, widths))
    print(line)
    print("  " + "-+-".join("-" * w for w in widths))
    for row in cells[1:]:
        print("  " + " | ".join(v.rjust(w) if i >= 2 else v.ljust(w)
                                for i, (v, w) in enumerate(zip(row, widths))))


def make_tables(raw_csv: str, quiet: bool = False) -> None:
    rows = load_rows(raw_csv)
    out_dir = os.path.dirname(raw_csv) or "."

    h1, b1 = table_by_case(rows)
    h2, b2 = table_summary(rows)
    p1 = os.path.join(out_dir, "table_by_case.csv")
    p2 = os.path.join(out_dir, "table_summary.csv")
    write_table(p1, h1, b1)
    write_table(p2, h2, b2)

    if not quiet:
        print_table(h2, b2, "สรุป (เฉลี่ย 3 หลัง):")
        print(f"\nบันทึกตาราง: {p1}\n             {p2}")


if __name__ == "__main__":
    make_tables(sys.argv[1] if len(sys.argv) > 1 else os.path.join("results", "exact_greedy.csv"))
