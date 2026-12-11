"""ผลลัพธ์กลางที่ทุก solver (greedy / sa / tabu / ga / exact) คืนกลับมา"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SolveResult:
    panels: list = field(default_factory=list)   # list[Panel] ที่เลือกวาง
    objective: float = 0.0                       # NPV ของคำตอบ (บาท)
    energy: float = 0.0                          # E = ไฟที่ผลิตได้ต่อปี (หน่วย)
    time_s: float = 0.0                          # เวลาที่ใช้ (วินาที)
    optimal: bool = False                        # True ถ้าพิสูจน์แล้วว่าดีที่สุด (Exact เท่านั้น)
    bound: float | None = None                   # upper bound ของ NPV (Exact เท่านั้น)
    status: str = ""
    curve: list = field(default_factory=list)    # [(n, NPV, E, R)] ระหว่างค้นหา (ไว้วาดกราฟ NPV vs จำนวนแผง)
