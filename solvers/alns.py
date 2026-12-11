"""
solvers/alns.py — Adaptive Large Neighborhood Search: รื้อแผงออกทีละหลายแผง แล้ววางใหม่ (destroy / repair)
                  และเลือกวิธีรื้อ / วิธีวางที่เคยให้ผลดีบ่อยขึ้นเอง (adaptive)

ต่างจาก SA / Tabu ที่ขยับทีละ 1 แผง: ALNS เปลี่ยนคำตอบทีละ q แผง (q สุ่มตามขนาดหลังคา)
จึงจัดแถวรางใหม่ทั้งแถว หรือจัดพื้นที่ทั้งก้อนใหม่ได้ในครั้งเดียว

คำตอบ   = ชุดของ candidate ที่เลือกวาง (ไม่ทับกัน ทุกแผงเดินถึงได้)
เริ่มจาก = คำตอบของ Greedy

1 รอบ (iteration)
    1. สุ่มเลือก destroy 1 วิธี และ repair 1 วิธี ตามน้ำหนัก (roulette wheel)
    2. destroy: ถอดแผงออก q แผง (การถอดไม่ทำให้ทางเดินขาด)
         random   ถอดแบบสุ่ม
         worst    ถอดแผงที่ "ถอดแล้ว NPV เสียน้อยที่สุด" ก่อน เช่นแผงที่โดนเงา หรือแผงที่ต้องเปิดแถวรางเดี่ยว
                  (สุ่มแบบเอียงไปทางแผงที่แย่ y^p, p = worst_power)
         region   ถอดแผงที่อยู่ใกล้กันในพื้นที่เดียว (สุ่มจุดกลางจากแผงที่วาง แล้วถอด q แผงที่ใกล้ที่สุด)
         row      ถอดทั้งแถวราง (แผงแนวเดียวกันที่ต่อกัน) ของแผงที่สุ่มได้ แล้วแถวที่ใกล้ที่สุดต่อจนครบ q
    3. repair: เติมแผงทีละแผงจนกว่าจะไม่คุ้ม
         greedy   เลือกตำแหน่งที่ ΔNPV สูงสุด (คิดค่าแถวรางและขั้น inverter แบบเดียวกับ Greedy)
         random   สุ่ม 1 ใน k ตำแหน่งที่ ΔNPV สูงสุด (rcl_size) -> คำตอบหลากหลายขึ้น
         ทั้งสองแบบเติมต่อแม้ ΔNPV ของแผงถัดไปติดลบ (บางทีต้องวาง 2 แผงขึ้นไปถึงจะคุ้มค่าแถวราง/inverter)
         หยุดเมื่อเติมแล้ว NPV ไม่ดีขึ้น patience แผงติดกัน แล้วตัดแผงที่เติมหลังจุด NPV สูงสุดทิ้ง
         ตำแหน่งที่วางแล้วทางเดินขาด -> ข้าม
    4. รับคำตอบใหม่แบบ Simulated Annealing: ดีขึ้นรับเสมอ แย่ลงรับด้วยความน่าจะเป็น e^(ΔNPV / T)
         T0 = คำตอบที่แย่กว่าคำตอบเริ่มต้น w0 (%) ถูกรับด้วยความน่าจะเป็น 0.5   (Ropke & Pisinger, 2006)
         T ลดแบบ T = α·T จนเหลือ T0 × t_end_ratio ในรอบสุดท้าย
    5. ให้คะแนนวิธีที่ใช้: ได้คำตอบดีที่สุดใหม่ σ1 / ดีกว่าคำตอบปัจจุบัน σ2 / แย่กว่าแต่ถูกรับ σ3
       ทุก segment รอบ ปรับน้ำหนัก  w = (1 − r)·w + r·(คะแนน / จำนวนครั้งที่ใช้)

มีความสุ่ม: ใช้ seed (1-30 ในการทดลอง) -> seed เดียวกันได้ผลเดิม

อ้างอิง: Ropke, S., & Pisinger, D. (2006). An adaptive large neighborhood search heuristic for the
         pickup and delivery problem with time windows. Transportation Science, 40(4), 455–472.

รัน test: python3 -m solvers.alns   (รันจากโฟลเดอร์ rooftop-solar-optimization)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from candidates import Panel
from economics import PANEL_KWP, EconParams, inverter_cost, revenue
from solvers import SolveResult
from solvers.greedy import _revenue_after
from solvers.sa import _State
from walkway import WalkwayChecker

DESTROY = ("random", "worst", "region", "row")
REPAIR = ("greedy", "greedy_rcl")


@dataclass
class ALNSParams:
    max_iter: int = 1500              # จำนวนรอบ (1 รอบ = destroy + repair 1 ครั้ง)
    q_min: int = 2                    # ถอดอย่างน้อยกี่แผง
    q_max: int = 6                    # ถอดมากสุดกี่แผง
    q_frac: float = 0.25              # และไม่เกินสัดส่วนนี้ของจำนวนแผงที่วางอยู่
    worst_power: float = 3.0          # worst removal: ยิ่งมาก ยิ่งเลือกแผงที่แย่ที่สุดแน่นอน
    rcl_size: int = 3                 # random repair: สุ่มจาก k ตำแหน่งที่ดีที่สุด
    patience: int = 3                 # repair: หยุดเมื่อ NPV ไม่ดีขึ้นกี่แผงติดกัน
    w0: float = 0.005                 # T0: คำตอบที่แย่กว่า w0 (สัดส่วนของ NPV เริ่มต้น) รับได้ 50%
    t_end_ratio: float = 1e-3         # T สุดท้าย = T0 × t_end_ratio
    sigma: tuple[float, float, float] = (33.0, 9.0, 13.0)   # คะแนน: best ใหม่ / ดีกว่าเดิม / แย่กว่าแต่รับ
    reaction: float = 0.1             # r: ปรับน้ำหนักเร็วแค่ไหน
    segment: int = 50                 # ปรับน้ำหนักทุก ๆ กี่รอบ
    init: str = "greedy"              # "greedy" หรือ "empty"
    log_every: int = 10               # บันทึกเส้นการลู่เข้าทุก ๆ กี่รอบ


def default_params(size: int) -> ALNSParams:
    """ค่าตามขนาดหลังคา ตั้งให้เวลาต่อรอบใกล้เคียง SA (seed 1, หลังคาลำดับ 1 ของแต่ละแบบ บนเครื่องเดียวกัน):
        20x20: SA ~2.8 s  -> ALNS 1,700 รอบ ~1.5-3 s
        40x40: SA ~7.5-9 s -> ALNS 1,200 รอบ ~5-11 s (หลังคาสี่เหลี่ยมวางแผงมาก repair นานกว่า)
    หลังคาใหญ่วางได้ ~100 แผง จึงถอดทีละมากขึ้น แต่รอบน้อยลง (repair 1 ครั้งใช้เวลามากขึ้น)
    ถ้าเครื่องเร็ว/ช้าต่างไป ปรับจำนวนรอบได้ด้วย --max-iter"""
    if size <= 20:
        return ALNSParams(max_iter=1700, q_min=2, q_max=6)
    return ALNSParams(max_iter=1200, q_min=3, q_max=12)


# =============================================================================
# destroy / repair (ทำงานบน _State ของ SA)
# =============================================================================
class _Ops:
    def __init__(self, roof, cands: list[Panel], prm: EconParams, checker: WalkwayChecker, rng,
                 params: ALNSParams):
        self.roof, self.cands, self.prm, self.checker, self.rng, self.p = roof, cands, prm, checker, rng, params
        self.nc = len(cands)
        self.energy_of = np.array([p.energy for p in cands])
        self.R = np.array([p.r for p in cands])
        self.R2 = np.array([p.r2 for p in cands])
        self.C = np.array([p.c for p in cands])
        self.C2 = np.array([p.c2 for p in cands])
        self.cy = (self.R + self.R2) / 2.0          # จุดกลางแผง ใช้วัดระยะใน region / row removal
        self.cx = (self.C + self.C2) / 2.0
        self.e_stop = prm.load_kwh + prm.export_cap_kwh

    # ---------------------------------------------------------------- ตัวช่วย
    def free_mask(self, st: _State) -> np.ndarray:
        """candidate ไหนวางได้ตอนนี้ (ทุกช่องว่าง) — ใช้ prefix sum ของช่องที่มีแผง"""
        occ = (st.owner >= 0).astype(np.int32)
        S = np.zeros((occ.shape[0] + 1, occ.shape[1] + 1), dtype=np.int32)
        S[1:, 1:] = occ.cumsum(0).cumsum(1)
        used = S[self.R2, self.C2] - S[self.R, self.C2] - S[self.R2, self.C] + S[self.R, self.C]
        return (used == 0) & ~st.placed

    def remove_value(self, st: _State, i: int) -> float:
        """NPV หลังถอดแผง i (ยังไม่ถอดจริง)"""
        st.placed[i] = False
        r2 = st.runs - st.run_change_add(i)
        st.placed[i] = True
        return st.npv_of(len(st.sel) - 1, st.energy - self.cands[i].energy, r2)

    def run_of(self, st: _State, i: int) -> list[int]:
        """แผงทั้งแถวรางที่แผง i อยู่ (แผงแนวเดียวกันที่ต่อกันซ้าย-ขวา)"""
        out = [i]
        j = st.left[i]
        while j >= 0 and st.placed[j]:
            out.append(j)
            j = st.left[j]
        j = st.right[i]
        while j >= 0 and st.placed[j]:
            out.append(j)
            j = st.right[j]
        return out

    def n_remove(self, n: int) -> int:
        p = self.p
        hi = min(p.q_max, max(p.q_min, int(p.q_frac * n)))
        return min(n, int(self.rng.integers(p.q_min, hi + 1)))

    # ---------------------------------------------------------------- destroy
    def destroy(self, st: _State, kind: str) -> list[int]:
        """ถอดแผงออก คืน index ที่ถอด (การถอดอย่างเดียวไม่ทำให้ทางเดินขาด)"""
        n = len(st.sel)
        if n == 0:
            return []
        q = self.n_remove(n)
        rng = self.rng
        sel = np.array(st.sel)
        if kind == "random":
            out = [int(i) for i in rng.choice(sel, size=q, replace=False)]
        elif kind == "worst":
            left = list(st.sel)
            out = []
            for _ in range(q):                           # ทีละแผง: ค่าเปลี่ยนตามแผงที่ถอดไปแล้ว
                vals = np.array([self.remove_value(st, i) for i in left])
                order = np.argsort(-vals, kind="stable")  # ถอดแล้ว NPV เหลือมาก = แผงแย่
                k = int(len(order) * rng.random() ** self.p.worst_power)
                i = left.pop(int(order[k]))
                out.append(i)
                self._remove(st, i)
            return out
        elif kind == "region":
            c = int(sel[rng.integers(n)])
            d = np.maximum(np.abs(self.cy[sel] - self.cy[c]), np.abs(self.cx[sel] - self.cx[c]))
            out = [int(i) for i in sel[np.argsort(d, kind="stable")[:q]]]
        else:                                            # row
            c = int(sel[rng.integers(n)])
            d = np.maximum(np.abs(self.cy[sel] - self.cy[c]), np.abs(self.cx[sel] - self.cx[c]))
            out, seen = [], set()
            for i in sel[np.argsort(d, kind="stable")]:  # แถวของแผงที่สุ่ม แล้วแถวที่ใกล้ที่สุดถัดไป
                i = int(i)
                if i in seen:
                    continue
                run = self.run_of(st, i)
                seen.update(run)
                out += run
                if len(out) >= q:
                    break
        for i in out:
            self._remove(st, i)
        return out

    @staticmethod
    def _remove(st: _State, i: int) -> None:
        st.remove(i)
        st.value = st.npv_of(len(st.sel), st.energy, st.runs)

    # ---------------------------------------------------------------- repair
    def repair(self, st: _State, kind: str) -> list[int]:
        """เติมแผงทีละแผง คืน index ที่เติม (หลังตัดแผงท้ายที่ไม่คุ้มทิ้งแล้ว)"""
        prm, rng, p = self.prm, self.rng, self.p
        left = np.array(st.left)
        right = np.array(st.right)
        banned = np.zeros(self.nc, dtype=bool)          # วางแล้วทางเดินขาด
        added: list[int] = []
        best_val, best_k = st.value, 0
        while st.energy < self.e_stop:
            ok = self.free_mask(st) & ~banned
            if not ok.any():
                break
            n = len(st.sel)
            d_rev = _revenue_after(st.energy, self.energy_of, prm) - revenue(st.energy, prm)
            d_inv = inverter_cost(PANEL_KWP * (n + 1), prm) - inverter_cost(PANEL_KWP * n, prm)
            has_l = (left >= 0) & st.placed[np.maximum(left, 0)]
            has_r = (right >= 0) & st.placed[np.maximum(right, 0)]
            d_runs = 1 - has_l.astype(int) - has_r.astype(int)
            gain = d_rev - prm.cost_panel - d_inv - prm.cost_run * d_runs
            gain[~ok] = -np.inf
            order = np.argsort(-gain, kind="stable")
            n_ok = int(ok.sum())
            if kind == "greedy_rcl":                    # สุ่มลำดับใน k ตัวแรก
                k = min(p.rcl_size, n_ok)
                order = np.concatenate([rng.permutation(order[:k]), order[k:]])
            placed_one = False
            for j in order[:n_ok]:
                j = int(j)
                st.add(j)
                if st.walkway_ok():
                    placed_one = True
                    break
                st.remove(j)
                banned[j] = True
            if not placed_one:
                break
            st.value = st.npv_of(len(st.sel), st.energy, st.runs)
            added.append(j)
            if st.value > best_val + 1e-9:
                best_val, best_k = st.value, len(added)
            elif len(added) - best_k >= p.patience:
                break
        for j in reversed(added[best_k:]):              # ตัดแผงท้ายที่ไม่คุ้ม (ถอดไม่ทำให้ทางเดินขาด)
            st.remove(j)
        st.value = st.npv_of(len(st.sel), st.energy, st.runs)
        return added[:best_k]


# =============================================================================
# solve
# =============================================================================
def solve(roof: np.ndarray, cands: list[Panel], conflicts: list[set[int]], prm: EconParams,
          seed: int = 0, params: ALNSParams | None = None, checker: WalkwayChecker | None = None,
          init_panels: list[Panel] | None = None) -> SolveResult:
    """
    conflicts   : ไม่ได้ใช้ใน ALNS (รับไว้ให้ signature เหมือน SA / Tabu / GA และใช้ตอนรัน Greedy)
    seed        : seed ของการสุ่ม
    params      : ALNSParams (ไม่ใส่ = ค่าตามขนาดหลังคา)
    init_panels : คำตอบเริ่มต้น (ไม่ใส่ + init="greedy" -> รัน Greedy ให้)
    """
    t0 = time.perf_counter()
    params = params or default_params(max(roof.shape))
    checker = checker or WalkwayChecker(roof)
    rng = np.random.default_rng(seed)
    if not cands:
        return SolveResult(time_s=time.perf_counter() - t0, status="no candidates")
    ops = _Ops(roof, cands, prm, checker, rng, params)

    # ---- คำตอบเริ่มต้น
    if init_panels is None and params.init == "greedy":
        from solvers import greedy
        init_panels = greedy.solve(roof, cands, conflicts, prm, checker=checker).panels
    index = {(p.r, p.c, p.h, p.w): i for i, p in enumerate(cands)}
    st = _State(roof, cands, prm, checker)
    for p in init_panels or []:
        st.add(index[(p.r, p.c, p.h, p.w)])
    st.value = st.npv_of(len(st.sel), st.energy, st.runs)
    if not st.sel:                                     # หลังคาว่าง -> เติมก่อน 1 ครั้ง
        ops.repair(st, "greedy")

    # ---- อุณหภูมิ: คำตอบที่แย่กว่า w0 รับได้ 50%
    t_start = max(params.w0 * abs(st.value), 1.0) / math.log(2)
    alpha = params.t_end_ratio ** (1.0 / max(1, params.max_iter))
    temp = t_start

    w_d = np.ones(len(DESTROY))
    w_r = np.ones(len(REPAIR))
    s_d, n_d = np.zeros(len(DESTROY)), np.zeros(len(DESTROY))
    s_r, n_r = np.zeros(len(REPAIR)), np.zeros(len(REPAIR))
    used = {k: [0, 0] for k in DESTROY + REPAIR}      # วิธี -> [ใช้, ได้ best ใหม่]
    sig1, sig2, sig3 = params.sigma

    best_val = st.value
    best_sel = list(st.sel)
    history = [(0, time.perf_counter() - t0, st.value, best_val)]

    for it in range(1, params.max_iter + 1):
        d = int(rng.choice(len(DESTROY), p=w_d / w_d.sum()))
        r = int(rng.choice(len(REPAIR), p=w_r / w_r.sum()))
        old_val = st.value
        removed = ops.destroy(st, DESTROY[d])
        added = ops.repair(st, REPAIR[r])
        delta = st.value - old_val

        score = 0.0
        if delta > 1e-9 or (delta < -1e-9 and rng.random() < math.exp(delta / temp)):
            if st.value > best_val + 1e-9:
                best_val, best_sel = st.value, list(st.sel)
                score = sig1
                used[DESTROY[d]][1] += 1
                used[REPAIR[r]][1] += 1
            elif delta > 1e-9:
                score = sig2
            else:
                score = sig3
        elif abs(delta) <= 1e-9:
            pass                                        # คำตอบใหม่ NPV เท่าเดิม: รับไว้ (ช่วยขยับไปที่ใหม่) แต่ไม่ให้คะแนน
        else:                                           # ไม่รับ -> ย้อนกลับ
            for j in reversed(added):
                st.remove(j)
            for i in reversed(removed):
                st.add(i)
            st.value = st.npv_of(len(st.sel), st.energy, st.runs)

        s_d[d] += score
        n_d[d] += 1
        s_r[r] += score
        n_r[r] += 1
        used[DESTROY[d]][0] += 1
        used[REPAIR[r]][0] += 1
        if it % params.segment == 0:                    # ปรับน้ำหนัก
            rr = params.reaction
            for w, s, c in ((w_d, s_d, n_d), (w_r, s_r, n_r)):
                m = c > 0
                w[m] = (1 - rr) * w[m] + rr * s[m] / c[m]
                np.maximum(w, 0.05, out=w)              # ไม่ให้วิธีใดหายไปเลย
                s[:] = 0
                c[:] = 0
        temp *= alpha
        if it % params.log_every == 0:
            history.append((it, time.perf_counter() - t0, st.value, best_val))

    panels = [cands[i] for i in sorted(best_sel)]
    weights = ",".join(f"{k}:{w:.2f}" for k, w in zip(DESTROY + REPAIR, list(w_d) + list(w_r)))
    return SolveResult(
        panels=panels,
        objective=best_val,
        energy=sum(p.energy for p in panels),
        time_s=time.perf_counter() - t0,
        status=f"T0={t_start:,.0f} used/new-best=" + ",".join(f"{k}:{u}/{b}" for k, (u, b) in used.items())
               + f" weights={weights}",
        curve=history,                       # [(รอบ, เวลา, NPV ปัจจุบัน, NPV ดีที่สุด)]
    )


# =============================================================================
# Test — รันด้วย: python3 -m solvers.alns
# =============================================================================
if __name__ == "__main__":
    import sys

    from candidates import generate_candidates
    from conflict import build_conflicts
    from economics import PARAMS
    from evaluate import count_runs, is_feasible, objective
    from rooftop import ROOF_TYPES, generate_instance, make_rect_roof
    from solvers import greedy

    # Test 1: เริ่มจากหลังคาว่าง -> NPV ที่ ALNS จำไว้ต้องตรงกับคิดใหม่ทั้งหมด และคำตอบผ่านการตรวจ
    roof = make_rect_roof(14)
    cands = generate_candidates(roof)
    conf = build_conflicts(cands)
    res = solve(roof, cands, conf, PARAMS[20], seed=1, params=ALNSParams(max_iter=200, init="empty"))
    ok, why = is_feasible(res.panels, roof)
    assert ok, why
    assert abs(res.objective - objective(res.panels, PARAMS[20])) < 1e-3, (res.objective, objective(res.panels, PARAMS[20]))
    print(f"Test 1 ผ่าน: เริ่มจากหลังคาว่าง 14x14 -> {len(res.panels)} แผง NPV {res.objective:,.0f} (ตรงกับคิดใหม่)")

    # Test 2: seed เดิม -> ผลเดิม
    res2 = solve(roof, cands, conf, PARAMS[20], seed=1, params=ALNSParams(max_iter=200, init="empty"))
    assert res2.panels == res.panels
    print("Test 2 ผ่าน: seed เดิมได้ผลเดิม")

    # Test 3: destroy ทุกวิธี + repair ทุกวิธี ได้คำตอบที่ผ่านการตรวจ, NPV ตรง และย้อนกลับได้ตรง
    roof, _ = generate_instance(2, 1)
    cands = generate_candidates(roof)
    conf = build_conflicts(cands)
    chk = WalkwayChecker(roof)
    g = greedy.solve(roof, cands, conf, PARAMS[20], checker=chk)
    index = {(p.r, p.c, p.h, p.w): i for i, p in enumerate(cands)}
    ops = _Ops(roof, cands, PARAMS[20], chk, np.random.default_rng(0), ALNSParams())
    st = _State(roof, cands, PARAMS[20], chk)
    for p in g.panels:
        st.add(index[(p.r, p.c, p.h, p.w)])
    st.value = st.npv_of(len(st.sel), st.energy, st.runs)
    for t in range(200):
        before = (sorted(st.sel), st.runs, st.value)
        rem = ops.destroy(st, DESTROY[t % 4])
        add = ops.repair(st, REPAIR[t % 2])
        panels = [cands[i] for i in st.sel]
        ok, why = is_feasible(panels, roof)
        assert ok, why
        assert abs(st.value - objective(panels, PARAMS[20])) < 1e-3
        assert st.runs == count_runs(panels)
        if t % 3 == 0:                                   # ทดสอบการย้อนกลับ
            for j in reversed(add):
                st.remove(j)
            for i in reversed(rem):
                st.add(i)
            st.value = st.npv_of(len(st.sel), st.energy, st.runs)
            assert (sorted(st.sel), st.runs) == before[:2] and abs(st.value - before[2]) < 1e-6
    print("Test 3 ผ่าน: destroy/repair 200 ครั้ง ผ่านการตรวจ, NPV และจำนวนแถวรางตรง, ย้อนกลับได้ตรง")

    # Test 4: หลังคาทดลอง -> ไม่แย่กว่า Greedy และผ่านการตรวจ   (ข้ามได้ด้วย --quick)
    if "--quick" not in sys.argv:
        print("\nALNS (seed 1) บนหลังคาทดลอง:")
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
            print(f"  {shape}{n} seed {seed}: Greedy {g.objective:11,.0f} -> ALNS {len(r.panels):3d} แผง "
                  f"{count_runs(r.panels):3d} แถวราง NPV {r.objective:11,.0f} "
                  f"(+{100 * (r.objective - g.objective) / g.objective:.2f}%) | {r.time_s:.1f} s")
            print(f"      {r.status}")
        print("Test 4 ผ่าน: ALNS ไม่แย่กว่า Greedy และผ่านการตรวจทุกหลัง")
