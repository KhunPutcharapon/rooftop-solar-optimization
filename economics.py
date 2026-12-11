"""
economics.py — ต้นทุน รายได้ และ NPV ของระบบโซลาร์ (เป้าหมายใหม่ของโปรเจค)

    E      = Σ E(j,k) · X(j,k)                         ไฟที่ผลิตได้ทั้งระบบต่อปี (หน่วย)
    S      = min(E, L)                                  ไฟที่ใช้เอง
    B_t    = min(E − S, B_max)  เฉพาะปีที่ 1..T_buy      ไฟที่ขายคืน (หลังหมดสัญญา B_t = 0)
    C      = c_panel · n + C_inv(0.55 · n) + c_run · R  ต้นทุนครั้งแรก (R = จำนวนแถวราง)
    NPV    = Σ(t=1..25) [p_self · S + p_export · B_t] / (1 + i)^t − C

แถวราง (rail run): แผงแนวเดียวกันที่วางชิดกันต่อเนื่องเป็นเส้นตรงในแถวเดียวกัน ใช้รางชุดเดียว
    เริ่มแถวรางใหม่ 1 แถว = ค่าตัวยึดปลาย ขาตั้งปลายแถว เศษราง และค่าแรงตั้งแนว ≈ 2,300 บาท
    (ค่ารางปกติรวมอยู่ในค่าแผงรวมติดตั้ง 11,000 บาทแล้ว จึงคิดเฉพาะส่วนที่เพิ่มต่อแถว)

NPV ขึ้นกับคำตอบ 3 ค่า: จำนวนแผง n, ไฟรวม E, จำนวนแถวราง R -> คำนวณได้ใน O(1)

ที่มาของตัวเลข (ข้อมูล ณ พ.ย. 2569) อยู่ในตาราง "พารามิเตอร์ที่ใช้และที่มา" ของ proposal
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

PANEL_KWP = 0.55                 # แผง 550 W
YIELD_KWH_PER_KWP = 1475.0       # ไฟที่ผลิตได้ต่อ kWp ต่อปี (Karnasuta & Uptegrove, 2026)
PANEL_KWH_FULL = PANEL_KWP * YIELD_KWH_PER_KWP   # 1 แผงไม่โดนเงา = 811.25 หน่วย/ปี


@dataclass(frozen=True)
class EconParams:
    load_kwh: float                 # L: ไฟที่อาคารใช้ต่อปี
    price_self: float               # p_self: มูลค่าไฟที่ใช้เอง (บาท/หน่วย)
    price_export: float = 2.20      # ราคาขายคืน (บาท/หน่วย) โครงการโซลาร์ภาคประชาชน
    export_cap_kw: float = 5.0      # ขายคืนได้ไม่เกิน 5 kW ต่อมิเตอร์
    export_years: int = 10          # สัญญาขายคืน 10 ปี (sensitivity: 20 ปี)
    years: int = 25                 # อายุโครงการ
    discount: float = 0.065         # อัตราคิดลด 6.5%
    cost_panel: float = 11_000.0    # ค่าแผงรวมโครงยึดและติดตั้ง (บาท/แผง)
    cost_run: float = 2_300.0       # ค่าเริ่มแถวรางใหม่ 1 แถว (บาท): วัสดุ ~1,300 + ค่าแรง ~1,000 (สมมติ)
    # ราคา inverter เป็นขั้น: (ขนาดสูงสุด kW, ราคา) เรียงจากเล็กไปใหญ่
    #   3 / 5 kW  : ราคาขายปลีกจริง (HomePro, Advice)
    #   10 kW     : คำนวณจากราคาแพ็กเกจ 10 kW ลบค่าแผง
    #   12/15/20  : ประมาณต่อเส้นตรงจากช่วง 5 -> 10 kW (3,160 บาท/kW) เพราะหาราคาขายปลีกในไทยไม่ได้
    #               (เทียบลำดับขนาดกับราคา Huawei SUN2000-20KTL-M5 ในยุโรป ~2,290 ยูโร รวม VAT)
    #   เกิน 20 kW: ใช้ 20 kW หลายตัว
    inverter_steps: tuple[tuple[float, float], ...] = ((3.0, 26_600.0), (5.0, 30_200.0),
                                                       (10.0, 46_000.0), (12.0, 52_000.0),
                                                       (15.0, 62_000.0), (20.0, 78_000.0))

    @property
    def export_cap_kwh(self) -> float:
        """B_max: ประมาณเพดาน 5 kW เป็นพลังงานต่อปี = 5 x 1,475 = 7,375 หน่วย"""
        return self.export_cap_kw * YIELD_KWH_PER_KWP

    def with_export_years(self, years: int) -> "EconParams":
        """สร้างชุดพารามิเตอร์ใหม่ที่สัญญาขายคืนยาว years ปี (ใช้ทำ sensitivity)"""
        return replace(self, export_years=years)


# พารามิเตอร์ตามขนาดหลังคา (20 = บ้านเดี่ยวหลังใหญ่, 40 = อาคารสำนักงาน)
PARAMS = {
    20: EconParams(load_kwh=10_500.0, price_self=4.84),
    40: EconParams(load_kwh=94_000.0, price_self=3.95),
}


# =============================================================================
# 1) ต้นทุน
# =============================================================================
def inverter_cost(kw: float, prm: EconParams) -> float:
    """ราคา inverter ตามขนาดระบบ เกินขนาดใหญ่สุดใช้ตัวใหญ่สุดหลายตัว"""
    if kw <= 0:
        return 0.0
    for cap, price in prm.inverter_steps:
        if kw <= cap + 1e-9:
            return price
    big_cap, big_price = prm.inverter_steps[-1]
    return big_price * math.ceil(kw / big_cap - 1e-9)


def capex(n: int, prm: EconParams, runs: int = 0) -> float:
    """C = ค่าแผง x n + ค่า inverter + ค่าแถวราง x R"""
    return prm.cost_panel * n + inverter_cost(PANEL_KWP * n, prm) + prm.cost_run * runs


# =============================================================================
# 2) รายได้ + NPV
# =============================================================================
def _annuity(rate: float, years: int) -> float:
    """Σ(t=1..years) 1/(1+rate)^t = มูลค่าปัจจุบันของเงิน 1 บาททุกปีเป็นเวลา years ปี"""
    return sum(1.0 / (1.0 + rate) ** t for t in range(1, years + 1))


def split_energy(e_kwh: float, prm: EconParams) -> tuple[float, float]:
    """แบ่งไฟที่ผลิตได้ต่อปีเป็น (ใช้เอง S, ขายคืน B) ส่วนที่เกินเพดานขายคืนไม่มีมูลค่า"""
    s = min(e_kwh, prm.load_kwh)
    b = min(max(e_kwh - prm.load_kwh, 0.0), prm.export_cap_kwh)
    return s, b


def revenue(e_kwh: float, prm: EconParams) -> float:
    """มูลค่าปัจจุบันของรายได้ตลอดอายุโครงการ เมื่อผลิตไฟ e_kwh หน่วยต่อปี"""
    s, b = split_energy(e_kwh, prm)
    return (prm.price_self * s * _annuity(prm.discount, prm.years)
            + prm.price_export * b * _annuity(prm.discount, min(prm.export_years, prm.years)))


def npv(n: int, e_kwh: float, prm: EconParams, runs: int = 0) -> float:
    """NPV ของระบบที่มี n แผง ผลิตไฟรวม e_kwh หน่วยต่อปี จัดเป็น runs แถวราง"""
    if n == 0:
        return 0.0
    return revenue(e_kwh, prm) - capex(n, prm, runs)


def breakdown(n: int, e_kwh: float, prm: EconParams, runs: int = 0) -> dict:
    """รายละเอียดของ NPV (ไว้ใส่รายงาน / วาดกราฟ)"""
    s, b = split_energy(e_kwh, prm)
    pv_self = prm.price_self * s * _annuity(prm.discount, prm.years)
    pv_export = prm.price_export * b * _annuity(prm.discount, min(prm.export_years, prm.years))
    cost = capex(n, prm, runs) if n else 0.0
    return {"n": n, "runs": runs, "kWp": round(PANEL_KWP * n, 2), "E_kWh": round(e_kwh, 1),
            "self_kWh": round(s, 1), "export_kWh": round(b, 1),
            "pv_self": round(pv_self), "pv_export": round(pv_export), "capex": round(cost),
            "npv": round(pv_self + pv_export - cost)}


# =============================================================================
# Test — รันด้วย: python3 economics.py
# =============================================================================
if __name__ == "__main__":
    prm = PARAMS[20]

    # Test 1: ราคา inverter เป็นขั้น
    assert inverter_cost(0, prm) == 0
    assert inverter_cost(2.2, prm) == 26_600 and inverter_cost(3.0, prm) == 26_600
    assert inverter_cost(3.3, prm) == 30_200 and inverter_cost(5.5, prm) == 46_000
    assert inverter_cost(10.0, prm) == 46_000 and inverter_cost(10.45, prm) == 52_000
    assert inverter_cost(14.3, prm) == 62_000 and inverter_cost(20.0, prm) == 78_000
    assert inverter_cost(20.35, prm) == 156_000
    print("Test 1 ผ่าน: ราคา inverter ขึ้นเป็นขั้นตามขนาดระบบ")

    # Test 2: แบ่งไฟใช้เอง / ขายคืน / ทิ้ง
    assert split_energy(5_000, prm) == (5_000, 0)
    assert split_energy(12_000, prm) == (10_500, 1_500)
    assert split_energy(30_000, prm) == (10_500, prm.export_cap_kwh)
    print("Test 2 ผ่าน: ไฟเกิน L ขายคืน และเกินเพดานขายคืนไม่ได้เงิน")

    # Test 3: สัญญา 20 ปีต้องให้ NPV สูงกว่า 10 ปีเมื่อมีไฟขายคืน
    n = 20
    e = n * PANEL_KWH_FULL
    assert npv(n, e, prm.with_export_years(20)) > npv(n, e, prm)
    print("Test 3 ผ่าน: สัญญาขายคืนยาวขึ้น NPV สูงขึ้น")

    # Test 4: แถวรางเพิ่ม 1 แถว NPV ลด 2,300 บาท
    assert abs(npv(n, e, prm, runs=3) - npv(n, e, prm, runs=4) - 2_300) < 1e-6
    print("Test 4 ผ่าน: ค่าแถวรางหักออกจาก NPV ถูกต้อง")

    # ตาราง NPV เทียบจำนวนแผง (แผงไม่โดนเงา) -> เห็นจุดที่คุ้มที่สุด
    for size, prm in PARAMS.items():
        best = max(range(0, 301), key=lambda k: npv(k, k * PANEL_KWH_FULL, prm))
        print(f"\nหลังคา {size}x{size} (L = {prm.load_kwh:,.0f} หน่วย/ปี, p_self = {prm.price_self})"
              f" -> แผงไม่โดนเงาคุ้มที่สุดที่ {best} แผง")
        for k in sorted({1, 5, 6, 10, 13, 15, 18, 20, 30, best, 60, 100, 150}):
            d = breakdown(k, k * PANEL_KWH_FULL, prm)
            print(f"  n={k:3d} | {d['kWp']:5.2f} kWp | ใช้เอง {d['self_kWh']:8,.0f} | "
                  f"ขาย {d['export_kWh']:6,.0f} | ต้นทุน {d['capex']:9,} | NPV {d['npv']:11,}")
