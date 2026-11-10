"""ผลลัพธ์กลางที่ทุก solver (greedy / sa / exact) คืนกลับมา"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SolveResult:
    panels: list = field(default_factory=list)   # list[Panel] ที่เลือกวาง
    objective: int = 0                           # Z = Σ e(j,k)·X(j,k)
    time_s: float = 0.0                          # เวลาที่ใช้ (วินาที)
    optimal: bool = False                        # True ถ้าพิสูจน์แล้วว่าดีที่สุด (Exact เท่านั้น)
    bound: float | None = None                   # upper bound ของ Z (Exact เท่านั้น)
    status: str = ""
