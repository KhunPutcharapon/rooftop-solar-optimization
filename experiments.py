"""
experiments.py — ขั้นที่ 6 Experiment and Analysis: รันทีละโมเดล แล้วเก็บผลไว้ในโฟลเดอร์ของโมเดลนั้น

    results/
        greedy/   greedy_results.csv                    1 แถวต่อหลังคา
                  figures/layout_<หลังคา>.png            รูปวางแผง (พร้อมแนวราง)
                  figures/npv_curve_<หลังคา>.png         NPV เทียบจำนวนแผง
        exact/    exact_results.csv                     1 แถวต่อหลังคา (optimal? + ขอบบน)
                  figures/layout_<หลังคา>.png
        sa/ tabu/ ga/ ga_ls/ alns/ grasp/
                  <model>_runs.csv                      1 แถวต่อ 1 รอบการรัน (หลังคา x seed 1-30)
                  <model>_summary.csv                   สรุปต่อหลังคา: best / mean / SD / worst / เวลา / gap / hit rate
                  <model>_convergence.csv               NPV ระหว่างค้นหา (ไว้วาดกราฟการลู่เข้าใหม่)
                  figures/layout_<หลังคา>.png            คำตอบที่ดีที่สุดจาก 30 รอบ
                  figures/convergence_<หลังคา>.png       NPV ที่ดีที่สุดเทียบจำนวนรอบ (median + แถบ min–max)

    <หลังคา> = <รูปร่าง><ขนาด>_<ลำดับ>_seed<seed> เช่น rect20_1_seed101
    หลังคา 4 แบบ (สี่เหลี่ยม/ตัว L x 20x20/40x40) x แบบละ 3 หลัง = 12 หลัง

    <model>_summary.csv ใช้ค่าอ้างอิงจาก results/exact/exact_results.csv (ถ้ามี):
        Exact optimal -> gap เทียบคำตอบที่ดีที่สุดจริง และนับ hit rate
        ไม่ optimal   -> gap เทียบขอบบน (gap_to_bound)
    จึงควรรัน exact ก่อน sa / tabu / ga / alns / grasp

รัน (จากโฟลเดอร์ rooftop-solar-optimization):
    python experiments.py --model greedy --types 1 2 3 4
    python experiments.py --model exact  --types 1 2            # Exact ใช้กับ 20x20
    python experiments.py --model exact  --types 3 4 --time-limit 600   # 40x40: เอาขอบบน
    python experiments.py --model sa     --types 1 2 3 4 --runs 30
    python experiments.py --model sa     --workers 4             # รันหลาย seed พร้อมกัน
    python experiments.py --model tabu   --types 1 2 3 4 --runs 30 --workers 8
    python experiments.py --model ga     --types 1 2 3 4 --workers 8     # GA ล้วน
    python experiments.py --model ga_ls  --types 1 2 3 4 --workers 8     # GA + local search
    python experiments.py --model alns   --types 1 2 3 4 --runs 30 --workers 8
    python experiments.py --model grasp  --types 1 2 3 4 --runs 30 --workers 8
    sensitivity: --export-years 20 / --run-cost 1000  (ผลไปอยู่ใน results/<model>/<tag>/)
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import time
from dataclasses import replace

from candidates import generate_candidates
from conflict import build_conflicts
from economics import PARAMS
from evaluate import count_runs, optimality_gap, report
from rooftop import ROOF_TYPES, generate_instance
from walkway import WalkwayChecker

ROOFS_PER_TYPE = 3
REPORT_KEYS = ("n", "runs", "kWp", "E_kWh", "self_kWh", "export_kWh", "capex", "npv", "shaded_panels")


# =============================================================================
# ของที่ใช้ร่วมกันทุกโมเดล
# =============================================================================
def instances(types: list[int]):
    """หลังคาทดลองทีละหลัง: (ข้อมูลหลังคา, roof)"""
    for code in types:
        shape, n = ROOF_TYPES[code]
        for idx in range(1, ROOFS_PER_TYPE + 1):
            roof, seed = generate_instance(code, idx)
            yield {"type": code, "shape": shape, "size": n, "roof": idx, "seed": seed,
                   "tag": f"{shape}{n}_{idx}_seed{seed}"}, roof


def params_for(size: int, export_years: int | None, run_cost: float | None):
    prm = PARAMS[size]
    if export_years is not None:
        prm = prm.with_export_years(export_years)
    if run_cost is not None:
        prm = replace(prm, cost_run=run_cost)
    return prm


def out_dir(model: str, export_years: int | None, run_cost: float | None) -> str:
    """results/<model>/ หรือ results/<model>/<sensitivity tag>/"""
    parts = []
    if export_years is not None:
        parts.append(f"export{export_years}y")
    if run_cost is not None:
        parts.append(f"run{run_cost:g}")
    path = os.path.join("results", model, *(["_".join(parts)] if parts else []))
    os.makedirs(os.path.join(path, "figures"), exist_ok=True)
    return path


def write_csv(rows: list[dict], path: str) -> None:
    """เขียน CSV โดยเก็บแถวของหลังคาอื่นที่มีอยู่แล้วไว้ (รันทีละแบบหลังคาได้ ผลไม่ทับกัน)"""
    if not rows:
        return
    if os.path.exists(path):
        mine = {str(r["seed"]) for r in rows}
        with open(path, encoding="utf-8") as f:
            old = [r for r in csv.DictReader(f) if r.get("seed") not in mine]
        rows = sorted(old + rows, key=lambda r: (int(r["seed"]), int(r.get("run_seed") or 0),
                                                 int(r.get("iter") or 0)))
    cols = list(rows[0].keys())
    for r in rows[1:]:
        cols += [k for k in r if k not in cols]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def checked(panels, roof, prm, checker, time_s, who: str) -> dict:
    """ตรวจคำตอบด้วย evaluate (กรรมการกลาง) แล้วคืนตัวเลขที่ใช้ลง CSV"""
    info = report(panels, roof, prm, time_s=time_s, checker=checker)
    if not info["feasible"]:
        raise RuntimeError(f"{who}: คำตอบผิดเงื่อนไข — {info['reason']}")
    return {k: info[k] for k in REPORT_KEYS} | {"time_s": info["time_s"]}


def sub(panels, value) -> str:
    return f"{len(panels)} panels | {count_runs(panels)} rail runs | NPV {value:,.0f} THB"


def roof_title(base: dict) -> str:
    return f"{base['shape']} {base['size']}x{base['size']} | roof {base['roof']} (seed {base['seed']})"


# =============================================================================
# Greedy
# =============================================================================
def run_greedy(types, folder, prm_of, figures: bool) -> None:
    from solvers import greedy
    from viz import plot_layout, plot_npv_curve
    rows = []
    for base, roof in instances(types):
        prm = prm_of(base["size"])
        cands = generate_candidates(roof)
        conf = build_conflicts(cands)
        checker = WalkwayChecker(roof)
        res = greedy.solve(roof, cands, conf, prm, checker=checker)
        rows.append({**base, **checked(res.panels, roof, prm, checker, res.time_s, f"greedy {base['tag']}")})
        print(f"{base['tag']:<20} Greedy {sub(res.panels, res.objective)} | {res.time_s:.2f} s")
        if figures:
            fig = os.path.join(folder, "figures")
            plot_layout(roof, res.panels, f"Greedy | {roof_title(base)}\n{sub(res.panels, res.objective)}",
                        os.path.join(fig, f"layout_{base['tag']}.png"))
            long = greedy.solve(roof, cands, conf, prm, checker=checker, max_panels=10_000)
            plot_npv_curve(long.curve, prm, title=f"Greedy NPV vs panels | {roof_title(base)}",
                           save_path=os.path.join(fig, f"npv_curve_{base['tag']}.png"))
        write_csv(rows, os.path.join(folder, "greedy_results.csv"))


# =============================================================================
# Exact
# =============================================================================
def default_backend() -> str:
    try:
        import ortools  # noqa: F401
        return "cpsat"
    except ImportError:
        return "highs"


def run_exact(types, folder, prm_of, figures: bool, time_limit: float, backend: str) -> None:
    from solvers import exact, greedy
    from viz import plot_layout
    rows = []
    for base, roof in instances(types):
        prm = prm_of(base["size"])
        cands = generate_candidates(roof)
        checker = WalkwayChecker(roof)
        warm = greedy.solve(roof, cands, build_conflicts(cands), prm, checker=checker).panels
        res = exact.solve(roof, cands, prm, time_limit=time_limit, backend=backend, warm_start=warm)
        info = (checked(res.panels, roof, prm, checker, res.time_s, f"exact {base['tag']}")
                if res.panels else {k: "" for k in REPORT_KEYS} | {"time_s": round(res.time_s, 4)})
        bound = res.bound if res.bound is not None else ""
        rows.append({**base, **info, "optimal": res.optimal, "bound": round(bound) if bound != "" else "",
                     "gap_to_bound_%": (round(optimality_gap(res.objective, res.bound), 3)
                                        if res.panels and res.bound else ""),
                     "backend": backend, "time_limit_s": time_limit, "status": res.status})
        flag = "optimal" if res.optimal else "ยังไม่ optimal"
        print(f"{base['tag']:<20} Exact  {sub(res.panels, res.objective)} | {flag} | "
              f"bound {bound if bound == '' else f'{bound:,.0f}'} | {res.time_s:.1f} s")
        if figures:
            if res.panels:
                tag = "optimal" if res.optimal else f"best found in {time_limit:.0f} s (not optimal)"
                title = f"Exact ({tag}) | {roof_title(base)}\n{sub(res.panels, res.objective)}"
            else:
                title = f"Exact: no solution in {time_limit:.0f} s | {roof_title(base)}"
            plot_layout(roof, res.panels, title, os.path.join(folder, "figures", f"layout_{base['tag']}.png"))
        write_csv(rows, os.path.join(folder, "exact_results.csv"))


# =============================================================================
# SA / Tabu / GA / ALNS / GRASP (metaheuristic ที่รันหลาย seed)
# =============================================================================
META = {"sa": ("SA", "#1baf7a"), "tabu": ("Tabu", "#eda100"),     # ชื่อ + สีในกราฟ
        "ga": ("GA", "#e87ba4"), "ga_ls": ("GA+LS", "#008300"), "alns": ("ALNS", "#7b5cd6"),
        "grasp": ("GRASP", "#8a6d3b")}


def _meta_job(args):
    """1 รอบของ metaheuristic (แยกเป็นฟังก์ชันระดับบนสุด เพื่อรันหลาย process ได้)"""
    model, code, idx, run_seed, export_years, run_cost, max_iter = args
    from solvers import alns, ga, grasp, greedy, sa, tabu
    solver = {"sa": sa, "tabu": tabu, "ga": ga, "ga_ls": ga, "alns": alns, "grasp": grasp}[model]
    roof, _ = generate_instance(code, idx)
    size = ROOF_TYPES[code][1]
    prm = params_for(size, export_years, run_cost)
    cands = generate_candidates(roof)
    conf = build_conflicts(cands)
    checker = WalkwayChecker(roof)
    t0 = time.perf_counter()
    init = greedy.solve(roof, cands, conf, prm, checker=checker).panels       # เวลารวม Greedy ด้วย
    if solver is ga:                                   # GA ล้วน / GA + local search
        sp = ga.default_params(size, local=(model == "ga_ls"))
        if max_iter:
            sp = replace(sp, max_gen=max_iter)            # GA: --max-iter = จำนวนรุ่น
    else:
        sp = solver.default_params(size)
        if max_iter:
            sp = replace(sp, max_iter=max_iter)            # SA / Tabu: iteration, ALNS: รอบ destroy+repair, GRASP: จำนวนครั้งที่สร้างคำตอบใหม่
    res = solver.solve(roof, cands, conf, prm, seed=run_seed, params=sp, checker=checker, init_panels=init)
    total = time.perf_counter() - t0
    info = report(res.panels, roof, prm, time_s=total, checker=checker)
    if not info["feasible"]:
        raise RuntimeError(f"{model} {code}-{idx} seed {run_seed}: {info['reason']}")
    return run_seed, res.panels, info, res.curve, res.status


def load_reference(model_folder_of_exact: str) -> dict[int, dict]:
    """seed หลังคา -> ผลของ Exact (ถ้ามีไฟล์)"""
    path = os.path.join(model_folder_of_exact, "exact_results.csv")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {int(r["seed"]): r for r in csv.DictReader(f)}


def run_meta(model, types, folder, prm_of, figures: bool, n_runs: int, workers: int,
             export_years, run_cost, max_iter) -> None:
    """SA / Tabu / GA / ALNS / GRASP: รัน n_runs รอบ (seed 1..n_runs) ต่อหลังคา แล้วสรุป best / mean / SD / gap / hit rate"""
    from solvers import greedy
    from viz import plot_convergence, plot_layout
    name, color = META[model]
    exact_ref = load_reference(folder.replace(os.path.join("results", model), os.path.join("results", "exact")))
    run_rows, summary, conv_rows = [], [], []
    for base, roof in instances(types):
        prm = prm_of(base["size"])
        cands = generate_candidates(roof)
        g = greedy.solve(roof, cands, build_conflicts(cands), prm)
        jobs = [(model, base["type"], base["roof"], s, export_years, run_cost, max_iter)
                for s in range(1, n_runs + 1)]
        if workers > 1:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(workers) as ex:
                results = list(ex.map(_meta_job, jobs))
        else:
            results = [_meta_job(j) for j in jobs]

        # ---- ค่าอ้างอิง
        ref = exact_ref.get(base["seed"])
        ref_val, ref_kind = None, ""
        if ref and str(ref["optimal"]) == "True" and ref["npv"] != "":
            ref_val, ref_kind = float(ref["npv"]), "exact_optimal"
        elif ref and ref["bound"] != "":
            ref_val, ref_kind = float(ref["bound"]), "exact_bound"

        vals = []
        for run_seed, panels, info, curve, status in results:
            vals.append(info["npv"])
            row = {**base, "run_seed": run_seed, **{k: info[k] for k in REPORT_KEYS},
                   "time_s": info["time_s"], "greedy_npv": round(g.objective)}
            if ref_val is not None:
                row["gap_%"] = round(optimality_gap(info["npv"], ref_val), 3)
                row["ref"] = ref_kind
            run_rows.append(row)
            conv_rows += [{"seed": base["seed"], "tag": base["tag"], "run_seed": run_seed, "iter": c[0], "time_s": round(c[1], 4),
                           "npv_current": round(c[2]), "npv_best": round(c[3])} for c in curve]

        best_seed, best_panels, best_info, _, _ = max(results, key=lambda r: r[2]["npv"])
        times = [r[2]["time_s"] for r in results]
        srow = {**base, "runs": n_runs, "greedy_npv": round(g.objective),
                "best_npv": max(vals), "mean_npv": round(statistics.mean(vals)),
                "sd_npv": round(statistics.stdev(vals)) if len(vals) > 1 else 0,
                "worst_npv": min(vals), "best_n": best_info["n"], "best_rail_runs": best_info["runs"],
                "best_run_seed": best_seed, "mean_time_s": round(statistics.mean(times), 3),
                "improve_over_greedy_%": round(100 * (statistics.mean(vals) - g.objective) / abs(g.objective), 3),
                "ref": ref_kind, "ref_npv": round(ref_val) if ref_val is not None else ""}
        if ref_val is not None:
            srow["gap_best_%"] = round(optimality_gap(max(vals), ref_val), 3)
            srow["gap_mean_%"] = round(optimality_gap(statistics.mean(vals), ref_val), 3)
            if ref_kind == "exact_optimal":
                srow["hit_rate_%"] = round(100 * sum(v >= ref_val - 1 for v in vals) / len(vals), 1)
        summary.append(srow)

        hit = f" | hit {srow['hit_rate_%']:.0f}%" if "hit_rate_%" in srow else ""
        gap = f" | gap best {srow['gap_best_%']:.2f}% mean {srow['gap_mean_%']:.2f}% ({ref_kind})" \
            if ref_val is not None else ""
        print(f"{base['tag']:<20} {name} x{n_runs}: best {srow['best_npv']:,} mean {srow['mean_npv']:,} "
              f"SD {srow['sd_npv']:,} | Greedy {g.objective:,.0f}{gap}{hit} | {srow['mean_time_s']:.1f} s/รอบ")

        if figures:
            fig = os.path.join(folder, "figures")
            plot_layout(roof, best_panels,
                        f"{name} best of {n_runs} runs (seed {best_seed}) | {roof_title(base)}\n"
                        f"{sub(best_panels, best_info['npv'])}",
                        os.path.join(fig, f"layout_{base['tag']}.png"))
            refs = {"Greedy": g.objective}
            if ref_val is not None:
                refs["Exact optimum" if ref_kind == "exact_optimal" else "Exact upper bound"] = ref_val
            plot_convergence([r[3] for r in results], f"{name} convergence | {roof_title(base)}",
                             os.path.join(fig, f"convergence_{base['tag']}.png"), refs=refs,
                             color=color, label=name)

        write_csv(run_rows, os.path.join(folder, f"{model}_runs.csv"))
        write_csv(summary, os.path.join(folder, f"{model}_summary.csv"))
        write_csv(conv_rows, os.path.join(folder, f"{model}_convergence.csv"))


# =============================================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["greedy", "exact", "sa", "tabu", "ga", "ga_ls", "alns", "grasp"], required=True)
    ap.add_argument("--types", type=int, nargs="+", default=[1, 2],
                    help="รหัสแบบหลังคา 1-4 (1 rect20, 2 L20, 3 rect40, 4 L40) ค่าเริ่มต้น 1 2")
    ap.add_argument("--time-limit", type=float, default=300.0, help="Exact: เวลาสูงสุดต่อหลัง (วินาที)")
    ap.add_argument("--backend", choices=["cpsat", "highs"], default=None, help="Exact: solver")
    ap.add_argument("--runs", type=int, default=30, help="SA/Tabu/GA/ALNS/GRASP: จำนวนรอบ (seed 1..runs) ต่อหลังคา")
    ap.add_argument("--workers", type=int, default=1, help="SA/Tabu/GA/ALNS/GRASP: จำนวน process ที่รันพร้อมกัน")
    ap.add_argument("--max-iter", type=int, default=None,
                    help="SA/Tabu: จำนวน iteration, GA: จำนวนรุ่น, ALNS: จำนวนรอบ destroy+repair, GRASP: จำนวนครั้งที่สร้างคำตอบใหม่ ภายใน 1 รอบ (ไม่ใส่ = ค่าตามขนาดหลังคา)")
    ap.add_argument("--export-years", type=int, default=None, help="sensitivity: สัญญาขายคืน (ปี)")
    ap.add_argument("--run-cost", type=float, default=None, help="sensitivity: ค่าแถวราง (บาท)")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()

    folder = out_dir(a.model, a.export_years, a.run_cost)
    prm_of = lambda size: params_for(size, a.export_years, a.run_cost)   # noqa: E731
    t_all = time.perf_counter()
    if a.model == "greedy":
        run_greedy(a.types, folder, prm_of, not a.no_figures)
    elif a.model == "exact":
        backend = a.backend or default_backend()
        print(f"Exact backend = {backend}")
        run_exact(a.types, folder, prm_of, not a.no_figures, a.time_limit, backend)
    else:
        run_meta(a.model, a.types, folder, prm_of, not a.no_figures, a.runs, a.workers,
                 a.export_years, a.run_cost, a.max_iter)
    print(f"\nเสร็จใน {time.perf_counter() - t_all:.1f} s -> {folder}/")
