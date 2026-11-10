"""
rooftop.py — ขั้นที่ 1 Rooftop Modeling: สร้างหลังคาจำลอง 2D

ประเภทช่อง (ตาม proposal):
    GOOD     =  1  รับแสงดี   -> วางได้ + นับ coverage
    SHADE    =  0  ร่มเงา     -> วางทับได้ แต่ไม่นับ coverage
    OBSTACLE =  2  สิ่งกีดขวาง -> วางทับไม่ได้ (ช่องระบายอากาศ / คอมเพรสเซอร์แอร์)
    OUTSIDE  = -1  นอกหลังคา  -> วางไม่ได้ (ใช้กับหลังคาตัว L)

1 ช่อง = 0.6 x 0.6 ม.

ไฟล์ .txt (1 ตัวอักษร = 1 ช่อง):  '.' GOOD   's' SHADE   '#' OBSTACLE   '-' OUTSIDE
"""
from __future__ import annotations

import numpy as np

GOOD, SHADE, OBSTACLE, OUTSIDE = 1, 0, 2, -1
CELL_SIZE_M = 0.6

_CHAR_TO_VAL = {".": GOOD, "s": SHADE, "#": OBSTACLE, "-": OUTSIDE}
_VAL_TO_CHAR = {v: k for k, v in _CHAR_TO_VAL.items()}

# รหัสแบบหลังคา (ใช้คำนวณ seed = รหัสแบบ x 100 + ลำดับหลังคา)
ROOF_TYPES = {
    1: ("rect", 20),
    2: ("L", 20),
    3: ("rect", 40),
    4: ("L", 40),
}

OBSTACLE_RATIO = 0.05
SHADE_RATIO = 0.10
RATIO_TOLERANCE = 0.01   # ±1%


# ---------------------------------------------------------------- รูปหลังคา
def make_rect_roof(n: int) -> np.ndarray:
    """หลังคาสี่เหลี่ยม n x n ช่อง รับแสงดีทั้งหมด"""
    return np.full((n, n), GOOD, dtype=int)


def make_L_roof(n: int) -> np.ndarray:
    """หลังคาตัว L: กรอบ n x n แล้วตัดมุมขวาบนขนาด (n/2) x (n/2) ออก (เหลือ 75%)"""
    roof = make_rect_roof(n)
    roof[: n // 2, n - n // 2:] = OUTSIDE
    return roof


def make_shape(shape: str, n: int) -> np.ndarray:
    if shape == "rect":
        return make_rect_roof(n)
    if shape == "L":
        return make_L_roof(n)
    raise ValueError(f"ไม่รู้จักรูปหลังคา {shape!r}")


# ---------------------------------------------------------------- สิ่งกีดขวาง
def place_obstacles(roof: np.ndarray, ratio: float, rng: np.random.Generator) -> None:
    """สุ่มวางช่องระบายอากาศ (1x1) และคอมเพรสเซอร์แอร์ (1x2 หรือ 2x1) บนช่อง GOOD
    จนจำนวนช่องสิ่งกีดขวางเท่ากับ ratio ของพื้นที่หลังคา (แก้ roof ในที่)"""
    target = round(ratio * roof_area(roof))
    placed = 0
    rows, cols = roof.shape
    for _ in range(100_000):
        if placed >= target:
            break
        remaining = target - placed
        if remaining >= 2 and rng.random() < 0.5:
            h, w = (1, 2) if rng.random() < 0.5 else (2, 1)   # คอมเพรสเซอร์แอร์
        else:
            h, w = 1, 1                                        # ช่องระบายอากาศ
        r = int(rng.integers(0, rows - h + 1))
        c = int(rng.integers(0, cols - w + 1))
        block = roof[r:r + h, c:c + w]
        if (block == GOOD).all():
            block[:] = OBSTACLE
            placed += h * w


# ---------------------------------------------------------------- ร่มเงา
def edge_band(roof: np.ndarray, depth: int = 3) -> np.ndarray:
    """mask ของช่องบนหลังคาที่อยู่ห่างจากขอบหลังคาไม่เกิน depth ช่อง (ตัดหลังคาเป็นกรอบที่สามารถวางร่มเงาได้)"""
    outside = np.pad(roof == OUTSIDE, depth, constant_values=True)
    near = outside.copy()
    for _ in range(depth):
        grown = near.copy()
        grown[1:, :] |= near[:-1, :]
        grown[:-1, :] |= near[1:, :]
        grown[:, 1:] |= near[:, :-1]
        grown[:, :-1] |= near[:, 1:]
        near = grown
    near = near[depth:-depth, depth:-depth]
    return near & (roof != OUTSIDE)


def place_shade(roof: np.ndarray, ratio: float, rng: np.random.Generator,
                depth: int = 3, cluster_size: tuple[int, int] = (3, 8)) -> None:
    """สุ่มวางเงาเป็นกลุ่มก้อนเล็ก ๆ เฉพาะบริเวณขอบหลังคา (จำลองเงาต้นไม้)
    จนจำนวนช่องเงาเท่ากับ ratio ของพื้นที่หลังคา (แก้ roof ในที่)"""
    target = round(ratio * roof_area(roof))
    band = edge_band(roof, depth)
    placed = 0
    for _ in range(100_000):
        if placed >= target:
            break
        seeds = np.argwhere(band & (roof == GOOD))
        if len(seeds) == 0:
            break
        size = min(int(rng.integers(cluster_size[0], cluster_size[1] + 1)), target - placed)
        cluster = [tuple(seeds[rng.integers(len(seeds))])]
        roof[cluster[0]] = SHADE
        while len(cluster) < size:                   # ขยายก้อนแบบสุ่มทีละช่อง
            r, c = cluster[rng.integers(len(cluster))]
            dr, dc = [(1, 0), (-1, 0), (0, 1), (0, -1)][rng.integers(4)]
            nr, nc = r + dr, c + dc
            if (0 <= nr < roof.shape[0] and 0 <= nc < roof.shape[1]
                    and band[nr, nc] and roof[nr, nc] == GOOD):
                roof[nr, nc] = SHADE
                cluster.append((nr, nc))
            elif all(not (0 <= r2 < roof.shape[0] and 0 <= c2 < roof.shape[1]
                          and band[r2, c2] and roof[r2, c2] == GOOD)
                     for r2, c2 in _neighbors_of_cluster(cluster)):
                break                                # ขยายต่อไม่ได้แล้ว
        placed += len(cluster)


def _neighbors_of_cluster(cluster):
    for r, c in cluster:
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yield r + dr, c + dc


# ---------------------------------------------------------------- ตรวจ + seed
def roof_area(roof: np.ndarray) -> int:
    return int((roof != OUTSIDE).sum())


def ratios(roof: np.ndarray) -> dict[str, float]:
    a = roof_area(roof)
    return {"obstacle": (roof == OBSTACLE).sum() / a, "shade": (roof == SHADE).sum() / a}


def check_roof(roof: np.ndarray) -> tuple[bool, str]:
    """ข้อ 4: สัดส่วนสิ่งกีดขวาง/ร่มเงาคลาดเคลื่อนไม่เกิน ±1%
    TODO: เพิ่มเงื่อนไข 'วางแผงได้มากพอ' เมื่อตกลงนิยามแล้ว"""
    rt = ratios(roof)
    if abs(rt["obstacle"] - OBSTACLE_RATIO) > RATIO_TOLERANCE:
        return False, f"สิ่งกีดขวาง {rt['obstacle']:.1%} ไม่อยู่ในช่วง 5%±1%"
    if abs(rt["shade"] - SHADE_RATIO) > RATIO_TOLERANCE:
        return False, f"ร่มเงา {rt['shade']:.1%} ไม่อยู่ในช่วง 10%±1%"
    return True, ""


def generate_roof(shape: str, n: int, seed: int,
                  obstacle_ratio: float = OBSTACLE_RATIO,
                  shade_ratio: float = SHADE_RATIO) -> np.ndarray:
    """สร้างหลังคา 1 หลังจาก seed ที่กำหนด (ไม่ตรวจ)"""
    rng = np.random.default_rng(seed)
    roof = make_shape(shape, n)
    place_obstacles(roof, obstacle_ratio, rng)   # วางสิ่งกีดขวางก่อน
    place_shade(roof, shade_ratio, rng)          # แล้วจึงวางเงาบนช่องที่เหลือ
    return roof


def generate_instance(type_code: int, index: int, max_retry: int = 20) -> tuple[np.ndarray, int]:
    """ข้อ 5: seed = รหัสแบบ x 100 + ลำดับหลังคา ถ้าไม่ผ่านการตรวจให้ +10 แล้วสุ่มใหม่
    คืน (roof, seed ที่ใช้จริง)"""
    shape, n = ROOF_TYPES[type_code]
    seed = type_code * 100 + index
    for _ in range(max_retry):
        roof = generate_roof(shape, n, seed)
        ok, _ = check_roof(roof)
        if ok:
            return roof, seed
        seed += 10
    raise RuntimeError(f"สร้างหลังคาแบบ {type_code} ลำดับ {index} ไม่ผ่านการตรวจใน {max_retry} ครั้ง")


# ---------------------------------------------------------------- ไฟล์ / แสดงผล
def load_rooftop(path: str) -> np.ndarray:
    with open(path, encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    width = max(len(ln) for ln in lines)
    roof = np.full((len(lines), width), OUTSIDE, dtype=int)
    for r, ln in enumerate(lines):
        for c, ch in enumerate(ln):
            if ch not in _CHAR_TO_VAL:
                raise ValueError(f"ตัวอักษรไม่รู้จัก {ch!r} ที่บรรทัด {r + 1} คอลัมน์ {c + 1}")
            roof[r, c] = _CHAR_TO_VAL[ch]
    return roof


def save_rooftop(roof: np.ndarray, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(to_text(roof) + "\n")


def to_text(roof: np.ndarray) -> str:
    return "\n".join("".join(_VAL_TO_CHAR[int(v)] for v in row) for row in roof)


def summary(roof: np.ndarray) -> str:
    rt = ratios(roof)
    return (f"{roof.shape[0]}x{roof.shape[1]} | พื้นที่หลังคา {roof_area(roof)} ช่อง | "
            f"แสงดี {int((roof == GOOD).sum())} | "
            f"เงา {int((roof == SHADE).sum())} ({rt['shade']:.1%}) | "
            f"สิ่งกีดขวาง {int((roof == OBSTACLE).sum())} ({rt['obstacle']:.1%})")


if __name__ == "__main__":
    import os
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rooftops")
    os.makedirs(out_dir, exist_ok=True)

    for code, (shape, n) in ROOF_TYPES.items():
        for idx in (1, 2, 3):
            roof, seed = generate_instance(code, idx)
            path = os.path.join(out_dir, f"{shape}{n}_{idx}_seed{seed}.txt")
            save_rooftop(roof, path)
            assert (load_rooftop(path) == roof).all()
            print(f"แบบ {code} ({shape} {n}x{n}) หลังที่ {idx} seed={seed}: {summary(roof)}")

    # ความสม่ำเสมอ: seed เดิมต้องได้หลังคาเดิม
    assert (generate_roof("L", 20, 201) == generate_roof("L", 20, 201)).all()
    # เงาต้องอยู่ในแถบขอบเท่านั้น
    roof, _ = generate_instance(4, 1)
    assert not ((roof == SHADE) & ~edge_band(roof)).any()
    print("\nตัวอย่างหลังคาตัว L 20x20 (seed 201):")
    print(to_text(generate_instance(2, 1)[0]))
