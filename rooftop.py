"""
rooftop.py — ขั้นที่ 1 Rooftop Modeling: สร้างหลังคาจำลอง 2D (proposal ฉบับปรับปรุง)

ประเภทช่อง:
    GOOD     =  1  รับแสงดี                -> วางแผงได้
    SHADE    =  0  ร่มเงา                  -> วางแผงได้ แต่ผลิตไฟลดลง (ดู candidates.py)
    OUTSIDE  = -1  นอกหลังคา               -> วางไม่ได้ (ส่วนที่ตัดออกของหลังคาตัว L)
    สิ่งกีดขวาง (ค่า >= 2)                 -> วางไม่ได้ และเดินผ่านไม่ได้
        OBSTACLE = 2  สิ่งกีดขวางทั่วไป (ใช้กับหลังคาที่เขียนเอง / test)
        STAIR    = 3  ป้อมบันได / ช่องขึ้นหลังคา 4x4  -> เป็น "ทางขึ้น" ของการตรวจทางเดิน
        TANK     = 4  ถังน้ำ 2x2
        AC       = 5  คอมเพรสเซอร์แอร์ 2x2
        VENT     = 6  ช่องระบายอากาศ / จานดาวเทียม 1x1

1 ช่อง = 0.6 x 0.6 ม.

ระยะห่างจากขอบ (edge distance): ช่องที่ติดขอบหลังคา = 0, ถัดเข้ามา = 1, ...
    ใช้กับ (1) กฎตำแหน่งของสิ่งกีดขวาง (2) ระยะร่นจากขอบ (3) แถบที่วางเงาต้นไม้ได้

ร่มเงา (แผนที่เงาคงที่ คำนวณครั้งเดียวตอนสร้างหลังคา):
    (1) เงาจากของบนหลังคา: ป้อมบันได ถังน้ำ แอร์ และผนังกันตกรอบดาดฟ้า
        ใช้ "เงารวม" ช่วง 09:00–15:00 (เวลาสุริยะ) ของวันที่ 21 ธ.ค. ที่กรุงเทพฯ (กรณีแย่ที่สุดของปี)
        ช่องที่โดนเงาช่วงใดช่วงหนึ่งในเวลานี้ = เงา (หลักออกแบบโซลาร์: ไม่ให้แผงโดนเงา 9:00–15:00 ของเหมายัน)
        09:00 เงาไปทางตะวันตกเฉียงเหนือ ยาว 1.58H | 12:00 ไปทางเหนือ 0.76H | 15:00 ตะวันออกเฉียงเหนือ 1.58H
        -> เงารูปพัดทางเหนือของสิ่งกีดขวาง ทางใต้ไม่มีเงา
        H = ความสูงส่วนที่ยื่นเหนือผิวแผง (ผิวแผงสูง 0.5 ม. จากพื้นดาดฟ้า) ตามนิยามของมาตรฐาน
        เช่น ผนังกันตก 1.0 ม. -> H = 0.5 ม., ป้อมบันได 2.5 ม. -> H = 2.0 ม.
    (2) เงาต้นไม้ / อาคารข้างเคียง: สุ่มเป็นก้อนเล็ก ๆ ในแถบขอบหลังคา 5% ของพื้นที่
    ทิศของหลังคา: แถว 0 = ทิศเหนือ, คอลัมน์ 0 = ทิศตะวันตก

ไฟล์ .txt (1 ตัวอักษร = 1 ช่อง):
    '.' GOOD  's' SHADE  '-' OUTSIDE  '#' OBSTACLE  'S' STAIR  'T' TANK  'A' AC  'v' VENT
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

GOOD, SHADE, OUTSIDE = 1, 0, -1
OBSTACLE, STAIR, TANK, AC, VENT = 2, 3, 4, 5, 6
OBSTACLE_TYPES = (OBSTACLE, STAIR, TANK, AC, VENT)
CELL_SIZE_M = 0.6

_CHAR_TO_VAL = {".": GOOD, "s": SHADE, "-": OUTSIDE, "#": OBSTACLE,
                "S": STAIR, "T": TANK, "A": AC, "v": VENT}
_VAL_TO_CHAR = {v: k for k, v in _CHAR_TO_VAL.items()}

# รหัสแบบหลังคา (seed = รหัสแบบ x 100 + ลำดับหลังคา)
ROOF_TYPES = {
    1: ("rect", 20),
    2: ("L", 20),
    3: ("rect", 40),
    4: ("L", 40),
}

SETBACK_K = 1             # ระยะร่นจากขอบ: ห้ามวางแผงในช่องที่ห่างขอบ < k ช่อง (k = 1 คือ 0.6 ม.)
TREE_SHADE_RATIO = 0.05   # เงาต้นไม้ / อาคารข้างเคียง 5% ของพื้นที่หลังคา
SHADE_BAND = 3            # เงาต้นไม้อยู่เฉพาะช่องที่ห่างขอบไม่เกิน 3 ช่อง
RATIO_TOLERANCE = 0.01    # ±1%

# มุมแดดที่ใช้คำนวณเงา (gaisma.com, Bangkok, December solstice 09:00)
LATITUDE_DEG = 13.75          # กรุงเทพฯ
DECLINATION_DEG = -23.44      # 21 ธ.ค. (เหมายัน)
SHADOW_HOURS = tuple(range(9, 16))   # 09:00 ... 15:00 เวลาสุริยะ ทุก 1 ชม.
PARAPET_HEIGHT_M = 1.0    # ผนังกันตกรอบดาดฟ้า
PANEL_SURFACE_HEIGHT_M = 0.5   # ผิวแผงสูงจากพื้นดาดฟ้า (แผงตั้งบนโครงยึด)
                               # เงาคิดจาก "ส่วนที่ยื่นเหนือผิวแผง" = ความสูงของวัตถุ − 0.5 ม.
MIN_PLACEABLE_RATIO = 0.5  # "วางแผงได้มากพอ": ช่องที่วางแผงได้ต้อง >= 50% ของพื้นที่หลังคา


# =============================================================================
# 1) กฎของสิ่งกีดขวาง (ตาราง "กฎตำแหน่งของแต่ละชนิด" ใน proposal)
# =============================================================================
@dataclass(frozen=True)
class ObstacleRule:
    kind: int            # ค่าในช่อง (STAIR / TANK / AC / VENT)
    size: int            # ขนาดด้านละกี่ช่อง (สี่เหลี่ยมจัตุรัส)
    max_edge_dist: int   # ช่องที่ใกล้ขอบที่สุดของสิ่งกีดขวางต้องห่างขอบไม่เกินเท่านี้
    height_m: float = 0.0     # ความสูง (เมตร) ใช้คำนวณเงา  0 = ไม่ทำเงา
    clustered: bool = False   # True = ตัวที่ 2 เป็นต้นไปพยายามวางใกล้ตัวก่อนหน้า (แอร์)


RULES = {
    STAIR: ObstacleRule(STAIR, 4, 0, height_m=2.5),             # ติดขอบหลังคา, สูง 2.5 ม.
    TANK: ObstacleRule(TANK, 2, 2, height_m=1.8),               # ใกล้ขอบ (<= 2), สูง 1.8 ม. รวมขาตั้ง
    AC: ObstacleRule(AC, 2, 1, height_m=0.8, clustered=True),   # ติดขอบ (<= 1), สูง 0.8 ม.
    VENT: ObstacleRule(VENT, 1, 10**9),                         # ตรงไหนก็ได้, เตี้ย -> ไม่คิดเงา
}
PLACE_ORDER = (STAIR, TANK, AC, VENT)          # วางชิ้นใหญ่ก่อน ชิ้นเล็กทีหลัง

# จำนวนสิ่งกีดขวางตามขนาดหลังคา
OBSTACLE_COUNTS = {
    20: {STAIR: 1, TANK: 1, AC: 4, VENT: 4},      # บ้านเดี่ยวหลังใหญ่ หลังคาดาดฟ้า
    40: {STAIR: 2, TANK: 2, AC: 10, VENT: 10},    # อาคารสำนักงาน / พาณิชย์
}
CLUSTER_RADIUS = 3    # แอร์ตัวถัดไปพยายามวางห่างจากแอร์ตัวก่อนไม่เกิน 3 ช่อง


def is_obstacle(roof: np.ndarray) -> np.ndarray:
    return roof >= OBSTACLE


def on_roof(roof: np.ndarray) -> np.ndarray:
    return roof != OUTSIDE


# =============================================================================
# 2) รูปหลังคา
# =============================================================================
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


# =============================================================================
# 3) ระยะห่างจากขอบ
# =============================================================================
def edge_distance(roof: np.ndarray) -> np.ndarray:
    """dist[r, c] = จำนวนก้าว (บน/ล่าง/ซ้าย/ขวา) จากช่องนี้ไปถึงขอบหลังคา
    ช่องที่ติดขอบ array หรือติดช่อง OUTSIDE = 0, ช่อง OUTSIDE = -1
    (multi-source BFS เริ่มจากช่องที่ติดขอบทุกช่องพร้อมกัน)"""
    rows, cols = roof.shape
    inside = on_roof(roof)
    dist = np.full(roof.shape, -1, dtype=int)
    q: deque[tuple[int, int]] = deque()
    for r in range(rows):
        for c in range(cols):
            if not inside[r, c]:
                continue
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < rows and 0 <= nc < cols) or not inside[nr, nc]:
                    dist[r, c] = 0
                    q.append((r, c))
                    break
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and inside[nr, nc] and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                q.append((nr, nc))
    return dist


def setback_mask(roof: np.ndarray, k: int = SETBACK_K) -> np.ndarray:
    """True = ช่องในระยะร่น (บนหลังคาแต่ห่างขอบ < k ช่อง) -> ห้ามวางแผง"""
    d = edge_distance(roof)
    return on_roof(roof) & (d < k)


def placeable_mask(roof: np.ndarray, k: int = SETBACK_K) -> np.ndarray:
    """True = ช่องที่แผงทับได้: แสงดีหรือเงา และไม่อยู่ในระยะร่น"""
    return ((roof == GOOD) | (roof == SHADE)) & ~setback_mask(roof, k)


# =============================================================================
# 4) วางสิ่งกีดขวางตามจำนวนและกฎตำแหน่ง
# =============================================================================
def _valid_positions(roof: np.ndarray, dist: np.ndarray, rule: ObstacleRule) -> list[tuple[int, int]]:
    """มุมบนซ้ายทุกจุดที่วางสิ่งกีดขวางชนิดนี้ได้
    - ทุกช่องของสิ่งกีดขวางต้องเป็น GOOD (ไม่ทับของเดิม ไม่ล้นหลังคา)
    - ห้ามชิดสิ่งกีดขวางอื่น (เว้น 1 ช่องรอบตัว) ยกเว้นแอร์ชิดแอร์ได้
    - ช่องที่ใกล้ขอบที่สุดต้องห่างขอบไม่เกิน max_edge_dist"""
    rows, cols = roof.shape
    s = rule.size
    out = []
    for r in range(rows - s + 1):
        for c in range(cols - s + 1):
            block = roof[r:r + s, c:c + s]
            if not (block == GOOD).all():
                continue
            if dist[r:r + s, c:c + s].min() > rule.max_edge_dist:
                continue
            ring = roof[max(r - 1, 0):r + s + 1, max(c - 1, 0):c + s + 1]
            others = is_obstacle(ring) & ~((ring == AC) & (rule.kind == AC))
            if others.any():
                continue
            out.append((r, c))
    return out


def place_obstacles(roof: np.ndarray, counts: dict[int, int], rng: np.random.Generator) -> bool:
    """วางสิ่งกีดขวางครบตาม counts (แก้ roof ในที่) คืน False ถ้าวางไม่ครบ"""
    dist = edge_distance(roof)
    for kind in PLACE_ORDER:
        rule = RULES[kind]
        placed: list[tuple[int, int]] = []
        for _ in range(counts.get(kind, 0)):
            pos = _valid_positions(roof, dist, rule)
            if rule.clustered and placed:          # แอร์: เลือกจุดที่ใกล้แอร์ตัวก่อน ๆ ก่อน
                near = [(r, c) for r, c in pos
                        if min(max(abs(r - pr), abs(c - pc)) for pr, pc in placed) <= CLUSTER_RADIUS + rule.size]
                pos = near or pos
            if not pos:
                return False
            r, c = pos[int(rng.integers(len(pos)))]
            roof[r:r + rule.size, c:c + rule.size] = kind
            placed.append((r, c))
    return True


# =============================================================================
# 5) ร่มเงา: กลุ่มก้อนเล็ก ๆ ในแถบขอบหลังคา
# =============================================================================
def edge_band(roof: np.ndarray, depth: int = SHADE_BAND) -> np.ndarray:
    """mask ของช่องบนหลังคาที่ห่างขอบไม่เกิน depth ช่อง"""
    d = edge_distance(roof)
    return on_roof(roof) & (d < depth)


def place_shade(roof: np.ndarray, ratio: float, rng: np.random.Generator,
                depth: int = SHADE_BAND, cluster_size: tuple[int, int] = (3, 8)) -> int:
    """สุ่มวางเงาต้นไม้เป็นก้อนเล็ก ๆ บนช่อง GOOD ในแถบขอบหลังคา จนได้ ratio ของพื้นที่หลังคา
    คืนจำนวนช่องที่วางเงา"""
    target = round(ratio * roof_area(roof))
    band = edge_band(roof, depth)
    rows, cols = roof.shape
    placed = 0
    for _ in range(100_000):
        if placed >= target:
            break
        seeds = np.argwhere(band & (roof == GOOD))
        if len(seeds) == 0:
            break
        size = min(int(rng.integers(cluster_size[0], cluster_size[1] + 1)), target - placed)
        cluster = [tuple(int(v) for v in seeds[rng.integers(len(seeds))])]
        roof[cluster[0]] = SHADE
        stuck = 0
        while len(cluster) < size and stuck < 50:   # ขยายก้อนแบบสุ่มทีละช่อง
            r, c = cluster[rng.integers(len(cluster))]
            dr, dc = [(1, 0), (-1, 0), (0, 1), (0, -1)][rng.integers(4)]
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and band[nr, nc] and roof[nr, nc] == GOOD:
                roof[nr, nc] = SHADE
                cluster.append((nr, nc))
                stuck = 0
            else:
                stuck += 1
        placed += len(cluster)
    return placed


# =============================================================================
# 5.1) เงาจากของบนหลังคา (มุมแดดค่าเดียว)
# =============================================================================
def sun_position(hour: float, lat_deg: float = LATITUDE_DEG,
                 dec_deg: float = DECLINATION_DEG) -> tuple[float, float]:
    """(มุมเงย, มุมทิศ) ของดวงอาทิตย์ เป็นองศา ที่เวลาสุริยะ hour
    มุมทิศวัดตามเข็มนาฬิกาจากทิศเหนือ (90 = ตะวันออก, 180 = ใต้)"""
    la, de, h = np.radians(lat_deg), np.radians(dec_deg), np.radians(15.0 * (hour - 12))
    el = np.arcsin(np.sin(la) * np.sin(de) + np.cos(la) * np.cos(de) * np.cos(h))
    az = np.degrees(np.arctan2(np.sin(h), np.cos(h) * np.sin(la) - np.tan(de) * np.cos(la))) + 180.0
    return float(np.degrees(el)), float(az)


SUN_POSITIONS = tuple(sun_position(h) for h in SHADOW_HOURS)


def shadow_vector(height_m: float, elevation_deg: float, azimuth_deg: float) -> tuple[float, float]:
    """เวกเตอร์ของเงา (เลื่อนแถว, เลื่อนคอลัมน์) ในหน่วยช่อง สำหรับวัตถุสูง height_m
    เงาตกไปทางตรงข้ามดวงอาทิตย์ ยาว = ความสูง / tan(มุมเงย)
    แถวเพิ่ม = ไปทางใต้, คอลัมน์เพิ่ม = ไปทางตะวันออก"""
    length = height_m / np.tan(np.radians(elevation_deg)) / CELL_SIZE_M
    az = np.radians(azimuth_deg + 180.0)                 # ทิศที่เงาตก
    north, east = np.cos(az), np.sin(az)
    return -north * length, east * length


def _swept_rect(r0, c0, r1, c1, dr, dc, rows, cols) -> np.ndarray:
    """ช่องที่จุดกลางช่องอยู่ในพื้นที่ที่สี่เหลี่ยม [r0,r1) x [c0,c1) ลากไปตามเวกเตอร์ (dr, dc)
    จุด p อยู่ในเงา <=> มี t ใน [0,1] ที่ p − t·(dr,dc) อยู่ในสี่เหลี่ยม"""
    yy, xx = np.mgrid[0:rows, 0:cols] + 0.5              # จุดกลางของทุกช่อง
    lo = np.zeros((rows, cols))
    hi = np.ones((rows, cols))
    for p, a, b, d in ((yy, r0, r1, dr), (xx, c0, c1, dc)):
        if abs(d) < 1e-12:
            inside = (p >= a) & (p <= b)
            hi = np.where(inside, hi, -1.0)
            continue
        t1, t2 = (p - b) / d, (p - a) / d
        lo = np.maximum(lo, np.minimum(t1, t2))
        hi = np.minimum(hi, np.maximum(t1, t2))
    return lo <= hi


def object_shadow(roof: np.ndarray) -> np.ndarray:
    """mask ของช่องบนหลังคาที่โดนเงาจากป้อมบันได ถังน้ำ แอร์ และผนังกันตก
    ในช่วงใดช่วงหนึ่งของ SHADOW_HOURS (เงารวม)"""
    shadow = np.zeros(roof.shape, dtype=bool)
    for el, az in SUN_POSITIONS:
        shadow |= _shadow_at(roof, el, az)
    return shadow


def _shadow_at(roof: np.ndarray, el: float, az: float) -> np.ndarray:
    """เงาที่มุมแดดเดียว (มุมเงย el, มุมทิศ az)"""
    rows, cols = roof.shape
    shadow = np.zeros(roof.shape, dtype=bool)
    # ของที่วางบนหลังคา: ลากรูปฐานแต่ละชิ้นไปตามเวกเตอร์เงา
    for kind, rule in RULES.items():
        h = rule.height_m - PANEL_SURFACE_HEIGHT_M          # ส่วนที่ยื่นเหนือผิวแผง
        if h <= 0:
            continue
        dr, dc = shadow_vector(h, el, az)
        for block in _components(roof == kind):
            rs = [r for r, _ in block]
            cs = [c for _, c in block]
            shadow |= _swept_rect(min(rs), min(cs), max(rs) + 1, max(cs) + 1, dr, dc, rows, cols)
    # ผนังกันตก: ขอบทุกด้านของช่องหลังคาที่ติดนอกหลังคา = ผนังบาง ๆ 1 เส้น
    inside = on_roof(roof)
    h = PARAPET_HEIGHT_M - PANEL_SURFACE_HEIGHT_M
    if h <= 0:
        return shadow & inside
    dr, dc = shadow_vector(h, el, az)
    for r in range(rows):
        for c in range(cols):
            if not inside[r, c]:
                continue
            if r == 0 or not inside[r - 1, c]:            # ผนังด้านเหนือของช่อง
                shadow |= _swept_rect(r, c, r, c + 1, dr, dc, rows, cols)
            if r == rows - 1 or not inside[r + 1, c]:     # ด้านใต้
                shadow |= _swept_rect(r + 1, c, r + 1, c + 1, dr, dc, rows, cols)
            if c == 0 or not inside[r, c - 1]:            # ด้านตะวันตก
                shadow |= _swept_rect(r, c, r + 1, c, dr, dc, rows, cols)
            if c == cols - 1 or not inside[r, c + 1]:     # ด้านตะวันออก
                shadow |= _swept_rect(r, c + 1, r + 1, c + 1, dr, dc, rows, cols)
    return shadow & inside


def cast_shadows(roof: np.ndarray) -> None:
    """เปลี่ยนช่อง GOOD ที่โดนเงาจากของบนหลังคาเป็น SHADE (แก้ roof ในที่)"""
    roof[object_shadow(roof) & (roof == GOOD)] = SHADE


# =============================================================================
# 6) ตรวจหลังคา + seed
# =============================================================================
def roof_area(roof: np.ndarray) -> int:
    return int(on_roof(roof).sum())


def ratios(roof: np.ndarray) -> dict[str, float]:
    a = roof_area(roof)
    return {"obstacle": float(is_obstacle(roof).sum()) / a,
            "shade": float((roof == SHADE).sum()) / a,
            "placeable": float(placeable_mask(roof).sum()) / a}


def stairs_reachable(roof: np.ndarray) -> bool:
    """ทางขึ้นหลังคาเดินถึงพื้นที่วางแผงได้: ป้อมบันไดทุกจุดต้องติดช่องที่เดินได้
    และช่องนั้นต้องเชื่อมกับขอบหลังคา (หลังคาเปล่า ยังไม่มีแผง)"""
    from walkway import reachable_cells              # import ตอนใช้ กัน import วน
    reach = reachable_cells(roof, np.zeros(roof.shape, dtype=bool))
    rows, cols = roof.shape
    for block in _components(roof == STAIR):          # ป้อมบันไดทีละอัน
        touching = False
        for r, c in block:
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and reach[nr, nc]:
                    touching = True
        if not touching:
            return False
    return True


def _components(mask: np.ndarray) -> list[list[tuple[int, int]]]:
    """แยกกลุ่มช่องที่ติดกัน (บน/ล่าง/ซ้าย/ขวา) ของ mask"""
    seen = np.zeros(mask.shape, dtype=bool)
    groups = []
    for r0, c0 in np.argwhere(mask):
        if seen[r0, c0]:
            continue
        group, q = [], deque([(int(r0), int(c0))])
        seen[r0, c0] = True
        while q:
            r, c = q.popleft()
            group.append((r, c))
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if (0 <= nr < mask.shape[0] and 0 <= nc < mask.shape[1]
                        and mask[nr, nc] and not seen[nr, nc]):
                    seen[nr, nc] = True
                    q.append((nr, nc))
        groups.append(group)
    return groups


def check_roof(roof: np.ndarray, counts: dict[int, int] | None = None,
               tree_ratio: float | None = None) -> tuple[bool, str]:
    """ข้อ 4 ของการสุ่มหลังคา:
    (1) เงาต้นไม้คลาดเคลื่อนไม่เกิน ±1% (เงาจากของบนหลังคาไม่ตรวจ เพราะขึ้นกับตำแหน่งของ)
    (2) สิ่งกีดขวางวางครบตามจำนวน
    (3) ทางขึ้นหลังคาเดินถึงพื้นที่วางแผงได้
    (4) ช่องที่วางแผงได้ >= 50% ของหลังคา"""
    rt = ratios(roof)
    if tree_ratio is not None and abs(tree_ratio - TREE_SHADE_RATIO) > RATIO_TOLERANCE:
        return False, f"เงาต้นไม้ {tree_ratio:.1%} ไม่อยู่ในช่วง 5%±1%"
    if counts:
        for kind, k in counts.items():
            got = int((roof == kind).sum()) // (RULES[kind].size ** 2)
            if got != k:
                return False, f"สิ่งกีดขวางชนิด {kind} วางได้ {got} จาก {k}"
    if not stairs_reachable(roof):
        return False, "เดินจากป้อมบันไดไปพื้นที่วางแผงไม่ได้"
    if rt["placeable"] < MIN_PLACEABLE_RATIO:
        return False, f"ช่องที่วางแผงได้ {rt['placeable']:.1%} น้อยกว่า 50%"
    return True, ""


def generate_roof(shape: str, n: int, seed: int) -> tuple[np.ndarray, float] | None:
    """สร้างหลังคา 1 หลังจาก seed (ไม่ตรวจ) คืน (roof, สัดส่วนเงาต้นไม้)
    หรือ None ถ้าวางสิ่งกีดขวางไม่ครบ"""
    rng = np.random.default_rng(seed)
    roof = make_shape(shape, n)
    if not place_obstacles(roof, OBSTACLE_COUNTS[n], rng):   # ① วางสิ่งกีดขวาง
        return None
    cast_shadows(roof)                                        # ② เงาจากของบนหลังคา
    trees = place_shade(roof, TREE_SHADE_RATIO, rng)          # ③ เงาต้นไม้บนช่องที่เหลือ
    return roof, trees / roof_area(roof)


def generate_instance(type_code: int, index: int, max_retry: int = 20) -> tuple[np.ndarray, int]:
    """ข้อ 5: seed = รหัสแบบ x 100 + ลำดับหลังคา ถ้าไม่ผ่านการตรวจให้ +10 แล้วสุ่มใหม่
    คืน (roof, seed ที่ใช้จริง)"""
    shape, n = ROOF_TYPES[type_code]
    seed = type_code * 100 + index
    for _ in range(max_retry):
        out = generate_roof(shape, n, seed)
        if out is not None and check_roof(out[0], OBSTACLE_COUNTS[n], out[1])[0]:
            return out[0], seed
        seed += 10
    raise RuntimeError(f"สร้างหลังคาแบบ {type_code} ลำดับ {index} ไม่ผ่านการตรวจใน {max_retry} ครั้ง")


# =============================================================================
# 7) ไฟล์ / แสดงผล
# =============================================================================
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
    return (f"{roof.shape[0]}x{roof.shape[1]} | พื้นที่ {roof_area(roof)} ช่อง | "
            f"เงา {rt['shade']:.1%} | สิ่งกีดขวาง {rt['obstacle']:.1%} | "
            f"วางแผงได้ {rt['placeable']:.1%}")


# =============================================================================
# Test — รันด้วย: python3 rooftop.py
# =============================================================================
if __name__ == "__main__":
    import os

    # Test 1: edge distance ของหลังคา 5x5 -> ขอบ 0, วงใน 1, กลาง 2
    d = edge_distance(make_rect_roof(5))
    assert d[0, 0] == 0 and d[1, 1] == 1 and d[2, 2] == 2 and d[0, 2] == 0
    # หลังคาตัว L: ช่องที่ติดรอยเว้าต้องเป็น 0
    dl = edge_distance(make_L_roof(20))
    assert dl[10, 15] == 0 and dl[9, 9] == 0 and dl[5, 5] == 4
    print("Test 1 ผ่าน: edge distance ถูกทั้งสี่เหลี่ยมและตัว L")

    # Test 2: ระยะร่น k=1 -> วงนอกสุดวางไม่ได้
    pm = placeable_mask(make_rect_roof(6))
    assert not pm[0].any() and not pm[:, 0].any() and pm[1:5, 1:5].all()
    print("Test 2 ผ่าน: ระยะร่นตัดวงนอกสุดออก")

    # Test 3: มุมแดด + เงารวม 09:00–15:00
    el9, az9 = sun_position(9)
    el12, az12 = sun_position(12)
    el15, az15 = sun_position(15)
    assert abs(az12 - 180) < 1e-9 and abs(el12 - (90 - LATITUDE_DEG + DECLINATION_DEG)) < 1e-9
    assert abs(el9 - el15) < 1e-9 and abs((az9 - 180) + (az15 - 180)) < 1e-9   # เช้า/บ่ายสมมาตร
    dr, dc = shadow_vector(2.5, el9, az9)
    assert dr < 0 and dc < 0                       # 9 โมง: เงาไปทางเหนือ + ตะวันตก
    dr, dc = shadow_vector(2.5, el15, az15)
    assert dr < 0 and dc > 0                       # บ่าย 3: เงาไปทางเหนือ + ตะวันออก
    # ป้อมบันไดกลางหลังคาโล่ง: เงามีทั้งตะวันตกเฉียงเหนือและตะวันออกเฉียงเหนือ ไม่มีด้านใต้
    roof = make_rect_roof(30)
    roof[14:18, 14:18] = STAIR
    sh = object_shadow(roof) & (roof == GOOD) & ~object_shadow(make_rect_roof(30))  # ตัดเงาผนังออก
    assert sh[8:14, 8:14].any() and sh[8:14, 18:22].any() and sh[8:14, 14:18].any()
    assert not sh[18:, :].any()
    # ผนังกันตก 1 ม.: ผนังเหนือไม่ทอดเงาเข้าหลังคา, ผนังใต้/ตะวันออก/ตะวันตกทอดเงาเข้ามา
    sh = object_shadow(make_rect_roof(30))
    assert not sh[0, 5:25].any() and sh[29, :].all() and sh[:, 0].all() and sh[:, 29].all()
    assert not sh[3:27, 3:27].any()
    print(f"Test 3 ผ่าน: เงารวม 09:00–15:00 (9:00 มุมเงย {el9:.1f}° | 12:00 {el12:.1f}°) เป็นรูปพัดทางเหนือ")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rooftops")
    os.makedirs(out_dir, exist_ok=True)
    print()
    for code, (shape, n) in ROOF_TYPES.items():
        for idx in (1, 2, 3):
            roof, seed = generate_instance(code, idx)
            dist = edge_distance(roof)
            # Test 4: ทุกสิ่งกีดขวางอยู่ตามกฎตำแหน่ง และจำนวนครบ
            for kind, rule in RULES.items():
                cells = roof == kind
                assert cells.sum() == OBSTACLE_COUNTS[n][kind] * rule.size ** 2, (seed, kind)
                # ทุกชิ้นต้องอยู่ห่างขอบไม่เกินที่กฎกำหนด (ป้อมบันได = แตะขอบ)
                for block in _components(cells):
                    assert min(dist[r, c] for r, c in block) <= rule.max_edge_dist, (seed, kind)
            # Test 5: เงาที่อยู่นอกแถบขอบ ต้องมาจากเงาของบนหลังคาเท่านั้น
            assert not ((roof == SHADE) & ~edge_band(roof) & ~object_shadow(roof)).any()
            path = os.path.join(out_dir, f"{shape}{n}_{idx}_seed{seed}.txt")
            save_rooftop(roof, path)
            assert (load_rooftop(path) == roof).all()
            print(f"แบบ {code} ({shape} {n}x{n}) หลังที่ {idx} seed={seed}: {summary(roof)}")
    print("Test 4-5 ผ่าน: สิ่งกีดขวางครบและอยู่ตามกฎ, เงานอกขอบมาจากของบนหลังคาเท่านั้น")

    assert (generate_roof("L", 20, 201)[0] == generate_roof("L", 20, 201)[0]).all()
    print("\nตัวอย่างหลังคาตัว L 20x20:")
    print(to_text(generate_instance(2, 1)[0]))
