"""
solvers/tabu.py — Tabu Search: ทุกรอบเลือก move ที่ดีที่สุดในกลุ่มตัวอย่าง แล้ว "ห้ามย้อนกลับ" ช่วงหนึ่ง

ใช้ move ชุดเดียวกับ SA (add / remove / shift / relocate) และตัวช่วยคำนวณ ΔNPV ชุดเดียวกัน
ต่างจาก SA ที่ "กลยุทธ์" อย่างเดียว -> เทียบกันได้ตรง ๆ ว่ากลยุทธ์ไหนดีกว่า

1 รอบ (iteration)
    1. สุ่ม move มา sample_size ตัว (หา move ทุกตัวที่เป็นไปได้ช้าเกินไป: 40x40 มี candidate ~2,000)
    2. เรียงจาก ΔNPV มากไปน้อย
    3. เลือก move แรกที่ "ไม่ติด tabu" และทางเดินไม่ขาด  ->  ทำเลย แม้ ΔNPV จะติดลบ
       (ยอมให้คำตอบแย่ลงได้ เพื่อออกจากจุดที่ติด — คล้าย SA แต่ไม่สุ่ม เลือกตัวที่แย่ลงน้อยที่สุด)
    aspiration: move ที่ติด tabu แต่ทำให้ได้คำตอบดีที่สุดใหม่ -> ทำได้

tabu list (เก็บเป็น "ห้ามถึงรอบที่เท่าไร" ต่อ candidate)
    เพิ่งถอดแผง i  -> ห้ามใส่ i กลับ  tenure รอบ
    เพิ่งใส่แผง j  -> ห้ามถอด j       tenure รอบ
    tenure สุ่มในช่วง [tenure_min, tenure_max] ทุกครั้ง (กันวนซ้ำเป็นรอบ)

ถ้าไม่เจอคำตอบดีที่สุดใหม่ติดกัน restart_after รอบ -> กลับไปเริ่มที่คำตอบดีที่สุด แล้วล้าง tabu list
(intensification: กลับไปค้นรอบ ๆ คำตอบที่ดีที่สุด)

มีความสุ่ม (กลุ่มตัวอย่าง move, tenure): ใช้ seed (1-30 ในการทดลอง) -> seed เดียวกันได้ผลเดิม

รัน test: python3 -m solvers.tabu   (รันจากโฟลเดอร์ rooftop-solar-optimization)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from candidates import Panel
from economics import EconParams
from solvers import SolveResult
from solvers.sa import FREE_TRIES, MOVES, _State
from walkway import WalkwayChecker


@dataclass
class TabuParams:
    max_iter: int = 800               # จำนวนรอบ (1 รอบ = ประเมิน sample_size move แล้วทำ 1 move)
    sample_size: int = 150            # จำนวน move ที่สุ่มมาประเมินต่อรอบ
    tenure_min: int = 7               # ห้ามย้อนกลับอย่างน้อยกี่รอบ
    tenure_max: int = 15              # ... อย่างมากกี่รอบ
    restart_after: int = 100          # ไม่เจอคำตอบดีที่สุดใหม่ติดกันกี่รอบ -> กลับไปที่คำตอบดีที่สุด
    move_prob: tuple[float, float, float, float] = (0.25, 0.20, 0.40, 0.15)   # add/remove/shift/relocate
    init: str = "greedy"              # "greedy" หรือ "empty"
    log_every: int = 5                # บันทึกเส้นการลู่เข้าทุก ๆ กี่รอบ


def default_params(size: int) -> TabuParams:
    """ค่าตามขนาดหลังคา ตั้งให้เวลาต่อรอบใกล้เคียง SA (~2-3 s บน 20x20, ~6-8 s บน 40x40)
    เลือกจากการลองบนหลังคา seed 101/201/301/401 ภายใต้เวลาเท่ากัน:
        sample_size 20 / 60 / 120 / 150-200 / 300 / 400  x  restart_after 50 / 100 / 200 / 400 / 2000 / ไม่ restart
        - ไม่ restart หรือ restart ช้า: คำตอบไหลออกห่างคำตอบดีที่สุดเรื่อย ๆ แทบไม่ดีกว่า Greedy
        - หลังคาใหญ่ต้องการกลุ่มตัวอย่างใหญ่ (move ที่ดีหายากกว่า) แม้จะได้จำนวนรอบน้อยลง"""
    if size <= 20:
        return TabuParams(max_iter=800, sample_size=150, restart_after=100)
    return TabuParams(max_iter=600, sample_size=400, tenure_min=10, tenure_max=25, restart_after=100)


def solve(roof: np.ndarray, cands: list[Panel], conflicts: list[set[int]], prm: EconParams,
          seed: int = 0, params: TabuParams | None = None, checker: WalkwayChecker | None = None,
          init_panels: list[Panel] | None = None) -> SolveResult:
    """
    conflicts   : conflicts[i] = แผงที่ทับกับแผง i (ใช้เป็น "เพื่อนบ้าน" ของ move แบบ shift)
    seed        : seed ของการสุ่ม
    params      : TabuParams (ไม่ใส่ = ค่าตามขนาดหลังคา)
    init_panels : คำตอบเริ่มต้น (ไม่ใส่ + init="greedy" -> รัน Greedy ให้)
    """
    t0 = time.perf_counter()
    params = params or default_params(max(roof.shape))
    checker = checker or WalkwayChecker(roof)
    rng = np.random.default_rng(seed)
    nc = len(cands)
    if nc == 0:
        return SolveResult(time_s=time.perf_counter() - t0, status="no candidates")
    nbrs = [np.fromiter(conflicts[i], dtype=np.int64) for i in range(nc)]
    st = _State(roof, cands, prm, checker)

    # ---- คำตอบเริ่มต้น
    if init_panels is None and params.init == "greedy":
        from solvers import greedy
        init_panels = greedy.solve(roof, cands, conflicts, prm, checker=checker).panels
    index = {(p.r, p.c, p.h, p.w): i for i, p in enumerate(cands)}
    for p in init_panels or []:
        st.add(index[(p.r, p.c, p.h, p.w)])
    st.value = st.npv_of(len(st.sel), st.energy, st.runs)

    tabu_add = np.zeros(nc, dtype=np.int64)       # ห้ามใส่ candidate นี้จนถึงรอบที่ ...
    tabu_rem = np.zeros(nc, dtype=np.int64)       # ห้ามถอด candidate นี้จนถึงรอบที่ ...
    probs = np.array(params.move_prob, dtype=float)
    probs /= probs.sum()

    def random_free(ignore: int) -> int:
        for j in rng.integers(nc, size=FREE_TRIES):
            j = int(j)
            if not st.placed[j] and st.is_free(j, ignore=ignore):
                return j
        return -1

    def sample_move(kind: str):
        """สุ่ม move 1 ตัว คืน (ถอด, ใส่) หรือ None (เหมือน SA แต่ยังไม่คิด ΔNPV)"""
        n = len(st.sel)
        if kind == "add" or n == 0:
            j = random_free(-1)
            return None if j < 0 else (-1, j)
        if kind == "remove":
            return st.sel[int(rng.integers(n))], -1
        i = st.sel[int(rng.integers(n))]
        if kind == "shift":
            if len(nbrs[i]) == 0:
                return None
            j = int(nbrs[i][rng.integers(len(nbrs[i]))])
            return (i, j) if st.is_free(j, ignore=i) else None
        j = random_free(i)                                   # relocate
        return None if j < 0 else (i, j)

    def delta_of(rem: int, add: int) -> float:
        n2, e2, r2 = len(st.sel), st.energy, st.runs
        if rem >= 0:
            st.placed[rem] = False
            r2 -= st.run_change_add(rem)
            n2 -= 1
            e2 -= cands[rem].energy
        if add >= 0:
            r2 += st.run_change_add(add)
            n2 += 1
            e2 += cands[add].energy
        if rem >= 0:
            st.placed[rem] = True
        return st.npv_of(n2, e2, r2) - st.value

    def apply(rem: int, add: int) -> bool:
        if rem >= 0:
            st.remove(rem)
        if add >= 0:
            st.add(add)
            if not st.walkway_ok():
                st.remove(add)
                if rem >= 0:
                    st.add(rem)
                return False
        return True

    best_val = st.value
    best_sel = list(st.sel)
    history = [(0, 0.0, st.value, best_val)]
    since_best = 0
    n_moves = n_restarts = n_aspiration = 0

    for it in range(1, params.max_iter + 1):
        # 1) สุ่ม move มาประเมิน (ตัดตัวซ้ำ)
        seen = set()
        moves = []
        for k in rng.choice(4, size=params.sample_size, p=probs):
            mv = sample_move(MOVES[k])
            if mv is None or mv in seen:
                continue
            seen.add(mv)
            moves.append((delta_of(*mv), mv))
        moves.sort(key=lambda t: -t[0])

        # 2) ทำ move ที่ดีที่สุดที่ไม่ติด tabu (หรือ aspiration) และทางเดินไม่ขาด
        for delta, (rem, add) in moves:
            is_tabu = (rem >= 0 and tabu_rem[rem] >= it) or (add >= 0 and tabu_add[add] >= it)
            aspiration = st.value + delta > best_val + 1e-9
            if is_tabu and not aspiration:
                continue
            if not apply(rem, add):
                continue
            st.value += delta
            n_moves += 1
            n_aspiration += int(is_tabu)
            if rem >= 0:                                     # ห้ามใส่แผงที่เพิ่งถอดกลับ
                tabu_add[rem] = it + int(rng.integers(params.tenure_min, params.tenure_max + 1))
            if add >= 0:                                     # ห้ามถอดแผงที่เพิ่งใส่
                tabu_rem[add] = it + int(rng.integers(params.tenure_min, params.tenure_max + 1))
            break

        # 3) จำคำตอบดีที่สุด / restart
        if st.value > best_val + 1e-9:
            best_val = st.value
            best_sel = list(st.sel)
            since_best = 0
        else:
            since_best += 1
            if since_best >= params.restart_after:
                for i in list(st.sel):
                    st.remove(i)
                for i in best_sel:
                    st.add(i)
                st.value = best_val
                tabu_add[:] = 0
                tabu_rem[:] = 0
                since_best = 0
                n_restarts += 1
        if it % params.log_every == 0:
            history.append((it, time.perf_counter() - t0, st.value, best_val))

    panels = [cands[i] for i in sorted(best_sel)]
    return SolveResult(
        panels=panels,
        objective=best_val,
        energy=sum(p.energy for p in panels),
        time_s=time.perf_counter() - t0,
        status=f"moves={n_moves}/{params.max_iter} restarts={n_restarts} aspiration={n_aspiration}",
        curve=history,                               # [(รอบ, เวลา, NPV ปัจจุบัน, NPV ดีที่สุด)]
    )


# =============================================================================
# Test — รันด้วย: python3 -m solvers.tabu
# =============================================================================
if __name__ == "__main__":
    import sys

    from candidates import generate_candidates
    from conflict import build_conflicts
    from economics import PARAMS
    from evaluate import count_runs, is_feasible, objective
    from rooftop import ROOF_TYPES, generate_instance, make_rect_roof
    from solvers import greedy

    # Test 1: ค่า NPV ที่สะสมระหว่างทางต้องตรงกับคิดใหม่ทั้งหมด และคำตอบผ่านการตรวจ
    roof = make_rect_roof(14)
    cands = generate_candidates(roof)
    conf = build_conflicts(cands)
    res = solve(roof, cands, conf, PARAMS[20], seed=1, params=TabuParams(max_iter=400, init="empty"))
    ok, why = is_feasible(res.panels, roof)
    assert ok, why
    assert abs(res.objective - objective(res.panels, PARAMS[20])) < 1e-3
    print(f"Test 1 ผ่าน: เริ่มจากหลังคาว่าง 14x14 -> {len(res.panels)} แผง NPV {res.objective:,.0f} (ตรงกับคิดใหม่)")

    # Test 2: seed เดิม -> ผลเดิม
    res2 = solve(roof, cands, conf, PARAMS[20], seed=1, params=TabuParams(max_iter=400, init="empty"))
    assert res2.panels == res.panels
    print("Test 2 ผ่าน: seed เดิมได้ผลเดิม")

    # Test 3: หลังคาทดลอง -> ไม่แย่กว่า Greedy และผ่านการตรวจ   (ข้ามได้ด้วย --quick)
    if "--quick" not in sys.argv:
        print("\nTabu (seed 1) บนหลังคาทดลอง:")
        for code, (shape, n) in ROOF_TYPES.items():
            roof, seed = generate_instance(code, 1)
            cands = generate_candidates(roof)
            conf = build_conflicts(cands)
            g = greedy.solve(roof, cands, conf, PARAMS[n])
            r = solve(roof, cands, conf, PARAMS[n], seed=1)
            ok, why = is_feasible(r.panels, roof)
            assert ok, why
            assert abs(r.objective - objective(r.panels, PARAMS[n])) < 1e-3
            assert r.objective >= g.objective - 1e-6
            print(f"  {shape}{n} seed {seed}: Greedy {g.objective:11,.0f} -> Tabu {len(r.panels):3d} แผง "
                  f"{count_runs(r.panels):3d} แถวราง NPV {r.objective:11,.0f} "
                  f"(+{100 * (r.objective - g.objective) / g.objective:.2f}%) | {r.time_s:.1f} s | {r.status}")
        print("Test 3 ผ่าน: Tabu ไม่แย่กว่า Greedy และผ่านการตรวจทุกหลัง")
