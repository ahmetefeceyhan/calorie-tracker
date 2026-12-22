"""M2 — Tabak ve yemek geometrisi (#14). Model yok, yalnızca OpenCV; foto başına ~50 ms (Python, 2 çekirdek).

Akış:
  1. Küçült (uzun kenar 640) → kenar haritası (Canny, otomatik eşik)
  2. Tabak: konturlardan elips ADAYLARI → her aday, çevresi boyunca kenar desteği + boyut + merkezilik ile puanlanır
  3. Eğim: acos(b/a)
  4. Yemek maskesi: tabak kenar halkasının rengi (Lab) referans → renkten uzak pikseller tohum → GrabCut ile iyileştir
  5. Özellikler: log(yemek alanı / tabak alanı), tabak göreli boyutu, eğim, kap türü (tabak / kase / yok)

Not (rapora): Zayıf perspektif (affine) varsayımı altında alan ORANI korunur; bu yüzden oranı doğrudan görüntü
uzayında hesaplıyoruz. rectify() yalnızca görselleştirme ve ileride tam homografi için duruyor.
Dart portu (app/lib/m2_geometry/geometry.dart, #30) bu dosyadaki adımları ve sabitleri birebir izler; değişiklik
iki tarafa birden yapılmalı ve golden yeniden üretilmeli: python tests/make_m2_golden.py

Kendi fotoğraflarında denemek için (her biri için tabak/maske çizilmiş bir görsel kaydeder):
  python -m kalori.m2_geometry.features foto.jpg klasor/ --out runs/m2_debug
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WORK_SIDE = 640  # tabak bulma çözünürlüğü (uzun kenar)
MASK_SIDE = 320  # GrabCut çözünürlüğü (süreyi belirleyen adım; 640'ta ~4x yavaş)
MIN_PLATE_REL = 0.02  # tabak elipsi görüntünün en az bu kadarı (yandan çekimde tabak küçük görünür)
MAX_PLATE_REL = 0.95
MIN_AXIS_RATIO = 0.35  # b/a; daha basık elipsler (~70° eğim) güvenilmez
SUPPORT_MIN = 0.45  # elips çevresinin en az bu kadarı kenar pikseli üstünde olmalı
RIM_IN, RIM_OUT = 0.82, 0.94  # tabak rengi bu halkadan örneklenir (yarıçap oranı)
COLOR_THR_MIN = 27.0  # Lab uzaklığı alt sınırı (katı: renk farkı)
L_WEIGHT = 0.15  # katı eşikte parlaklığın ağırlığı: gölge çoğunlukla koyulaşmadır, renk az değişir
L_WEIGHT_LENIENT, COLOR_THR_MIN_LENIENT = 0.35, 12.0  # esnek eşik: koyu/dokulu yemek ve yedek yol
RIM_SAME_THR = 15.0  # kase çeperi: iç ve dış bandın renk farkı bundan küçükse aynı malzeme
TEX_THR = 14.0  # yerel L std (7x7): gölge pürüzsüz (~6-11), üzüm/pirinç dokulu
# Konturun en küçük döndürülmüş dikdörtgenini doldurma oranı: elips π/4 ≈ 0,79, tepsi (yuvarlatılmış dikdörtgen) ≥ 0,96.
# FPB'de tepsi kenarı tabak sanılıyordu (#21).
MAX_RECT_FILL = 0.90


@dataclass
class Ellipse:
    cx: float
    cy: float
    a: float  # yarı büyük eksen (px)
    b: float  # yarı küçük eksen
    angle: float  # derece, OpenCV fitEllipse açısı (büyük eksenin yönü değil, w ekseninin açısı)
    score: float = 0.0
    support: float = 0.0
    fit_err: float = 0.0

    def cv(self, scale: float = 1.0):
        # OpenCV ((cx,cy),(w,h),angle) — w, angle yönündeki tam eksen
        return ((self.cx * scale, self.cy * scale), (2 * self._w * scale, 2 * self._h * scale), self.angle)

    _w: float = 0.0
    _h: float = 0.0

    @property
    def area(self) -> float:
        return float(np.pi * self.a * self.b)

    def scaled(self, s: float) -> Ellipse:
        return Ellipse(
            self.cx * s,
            self.cy * s,
            self.a * s,
            self.b * s,
            self.angle,
            score=self.score,
            support=self.support,
            fit_err=self.fit_err,
            _w=self._w * s,
            _h=self._h * s,
        )


def _resize(img: np.ndarray, side: int = WORK_SIDE) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    s = side / max(h, w)
    if s >= 1:
        return img, 1.0
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


def _edges(gray: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    v = float(np.median(g))
    lo, hi = int(max(0, 0.66 * v)), int(min(255, 1.33 * v))
    e = cv2.Canny(g, max(lo, 20), max(hi, 60))
    return e


def _ellipse_mask(shape, e: Ellipse, scale_r: float = 1.0) -> np.ndarray:
    """Dolu elips maskesi (255 içeride). Analitik: piksel MERKEZİ elipsin içindeyse. cv2.ellipse'in çokgen
    yaklaşımı yerine bu kullanılır ki Dart portu (app/lib/m2_geometry) aynı pikselleri seçsin."""
    H, W = shape[:2]
    w, h = max(e._w * scale_r, 1e-6), max(e._h * scale_r, 1e-6)
    r = max(w, h)
    x0, x1 = max(0, int(np.floor(e.cx - r))), min(W, int(np.ceil(e.cx + r)) + 1)
    y0, y1 = max(0, int(np.floor(e.cy - r))), min(H, int(np.ceil(e.cy + r)) + 1)
    m = np.zeros((H, W), np.uint8)
    if x0 >= x1 or y0 >= y1:
        return m
    ang = np.radians(e.angle)
    c, s = np.cos(ang), np.sin(ang)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dx, dy = xx - e.cx, yy - e.cy
    u, v = dx * c + dy * s, -dx * s + dy * c  # w ekseni = açı yönü
    m[y0:y1, x0:x1] = ((u / w) ** 2 + (v / h) ** 2 <= 1.0) * 255
    return m


def _rect_fill(cnt: np.ndarray) -> float:
    """Kontur alanı / en küçük döndürülmüş dikdörtgenin alanı. Dikdörtgen benzeri (tepsi, kutu) şekillerde ~1."""
    (_, (w, h), _) = cv2.minAreaRect(cnt)
    return float(cv2.contourArea(cnt) / (w * h + 1e-6))


def _support(edges_dil: np.ndarray, e: Ellipse, n: int = 180) -> float:
    """Elips çevresinden n nokta; kaçı (genişletilmiş) kenar haritası üstünde?"""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ang = np.radians(e.angle)
    x = e.cx + e._w * np.cos(t) * np.cos(ang) - e._h * np.sin(t) * np.sin(ang)
    y = e.cy + e._w * np.cos(t) * np.sin(ang) + e._h * np.sin(t) * np.cos(ang)
    H, W = edges_dil.shape
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    if inside.mean() < MIN_INSIDE:  # tabağın önemli bir kısmı kadraj dışında: masa kenarı, uzak arka plan
        return 0.0
    xi, yi = x[inside].astype(int), y[inside].astype(int)
    return float((edges_dil[yi, xi] > 0).mean() * inside.mean() ** 0.5)


KMEANS_STEP, KMEANS_ITERS, KMEANS_EPS = 2, 20, 1.0


def _kmeans(feats: np.ndarray, k: int) -> np.ndarray:
    """Deterministik k-means; (H, W, 3) → (H, W) etiket. cv2.kmeans rastgele başlangıç kullanır ve tohumu Dart'tan
    ayarlanamaz; Dart portu (app/lib/m2_geometry) bu fonksiyonu adım adım aynen uygular.
    Fit her KMEANS_STEP. pikselde; başlangıç = parlaklık (1. öznitelik) sırasına göre k eşit gruba bölüp grup
    ortalamaları (aykırı piksele duyarsız); Lloyd adımları; sonda TÜM pikseller en yakın merkeze atanır."""
    H, W, _ = feats.shape
    sub = feats[::KMEANS_STEP, ::KMEANS_STEP].reshape(-1, 3)
    order = np.argsort(sub[:, 0], kind="stable")
    bounds = [len(order) * i // k for i in range(k + 1)]
    centers = np.stack([sub[order[bounds[i] : bounds[i + 1]]].mean(0) for i in range(k)])
    for _ in range(KMEANS_ITERS):
        lab = _nearest(sub, centers)
        new = centers.copy()
        for c in range(k):
            sel = lab == c
            if sel.any():
                new[c] = sub[sel].mean(0)
        shift = float(np.sqrt(((new - centers) ** 2).sum(1)).max())
        centers = new
        if shift < KMEANS_EPS:
            break
    return _nearest(feats.reshape(-1, 3), centers).reshape(H, W)


def _nearest(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """En yakın merkezin indeksi; eşitlikte küçük indeks (Dart'taki döngüyle aynı)."""
    best = np.zeros(len(x), np.int64)
    best_d = np.full(len(x), np.inf)
    for c, m in enumerate(centers):
        d = (x[:, 0] - m[0]) ** 2 + (x[:, 1] - m[1]) ** 2 + (x[:, 2] - m[2]) ** 2
        closer = d < best_d
        best[closer], best_d[closer] = c, d[closer]
    return best


MIN_INSIDE = (
    0.7  # elips çevresinin en az bu kadarı kadrajda (yakın çekimde tabak kenardan taşabilir; dev elips = masa kenarı)
)
REGION_MAX_BORDER = 0.35  # bölge konturunun en fazla bu kadarı kadraj kenarında olabilir
REGION_IOU_MIN = 0.86  # bölge adayı: doldurulmuş bölge ile uydurulan elipsin örtüşmesi


def _region_candidates(small: np.ndarray) -> list[Ellipse]:
    """Renk kümelemesi → büyük, deliksiz (yemek deliği doldurulmuş), elipse benzeyen bölgeler.
    Kenar tabanlı yolun kaçırdığı durumlar için: düşük kontrast (kırmızı tabak / ahşap masa), desenli kenar,
    kadrajdan taşan tabak. Kalite = doldurulmuş bölge ile elipsin IoU'su (görüntü içinde)."""
    H, W = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    feats = (lab * np.array([0.5, 1.0, 1.0], np.float32)).astype(np.float64)  # gölgeye dayanıklılık: L'nin ağırlığı az
    out: list[Ellipse] = []
    k3 = np.ones((5, 5), np.uint8)
    for k in (3, 4):
        labels = _kmeans(feats.reshape(H, W, 3), k)
        for c in range(k):
            m = cv2.morphologyEx((labels == c).astype(np.uint8), cv2.MORPH_OPEN, k3)
            n, cc, stats, _ = cv2.connectedComponentsWithStats(m)
            for i in range(1, n):
                if stats[i, cv2.CC_STAT_AREA] < MIN_PLATE_REL * H * W * 0.5:
                    continue
                comp = (cc == i).astype(np.uint8)
                cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cnt = max(cnts, key=cv2.contourArea)
                if _rect_fill(cnt) > MAX_RECT_FILL:  # tepsi / masa örtüsü / kutu
                    continue
                filled = np.zeros_like(comp)
                cv2.drawContours(filled, [cnt], -1, 1, -1)
                pts = cnt[:, 0, :]
                on_border = (pts[:, 0] <= 1) | (pts[:, 1] <= 1) | (pts[:, 0] >= W - 2) | (pts[:, 1] >= H - 2)
                fit = pts[~on_border]  # kadraj kenarındaki düz parça elipsi bozmasın
                if len(fit) < 30 or on_border.mean() > REGION_MAX_BORDER:  # kadraja değen bölge: masa/örtü, tabak değil
                    continue
                hole = float(filled.sum() - comp.sum()) / float(filled.sum())
                if hole < 0.015:  # tabakta yemek olur → bölgede delik; deliksiz yuvarlak bölge yemeğin kendisidir
                    continue
                (cx, cy), (w, h), ang = cv2.fitEllipse(fit.reshape(-1, 1, 2))
                a, b = max(w, h) / 2, min(w, h) / 2
                if b <= 0 or b / a < MIN_AXIS_RATIO or not MIN_PLATE_REL <= np.pi * a * b / (H * W) <= MAX_PLATE_REL:
                    continue
                e = Ellipse(cx, cy, a, b, ang, _w=w / 2, _h=h / 2)
                em = _ellipse_mask(small.shape, e) > 0
                inter = float((em & (filled > 0)).sum())
                iou = inter / float((em | (filled > 0)).sum() + 1e-6)
                inside = em.sum() / (np.pi * a * b + 1e-6)
                if iou < REGION_IOU_MIN or inside < MIN_INSIDE:
                    continue
                e.support = iou
                centrality = 1 - np.hypot((cx - W / 2) / W, (cy - H / 2) / H)
                e.score = iou * (np.pi * a * b / (H * W)) ** 0.5 * centrality
                out.append(e)
    return out


ARC_MIN_PTS = 80  # bu uzunluktan kısa yaylardan elips önerilmez
MAX_FIT_ERR = 0.08  # konturun uydurulan elipse ortalama uzaklığı (yarıçap oranı); dörtgen/kaşık ≈ 0,1+, elips ≈ 0,02


def _arc_segments(pts: np.ndarray) -> list[np.ndarray]:
    """Konturun kendisi + yarı uzunlukta, çeyrek adımlı yay pencereleri (kapalı kontur, başa sarar)."""
    n = len(pts)
    segs = [pts]
    if n >= 2 * ARC_MIN_PTS:
        L, step = n // 2, n // 4
        segs += [np.take(pts, np.arange(i, i + L) % n, axis=0) for i in range(0, n, step)]
    return segs


def _fit_err(pts: np.ndarray, e: Ellipse) -> float:
    """Noktaların elipse uzaklığı: ortalama |r - 1|, r = elips normuna göre yarıçap (1 = tam üstünde)."""
    ang = np.radians(e.angle)
    dx, dy = pts[:, 0] - e.cx, pts[:, 1] - e.cy
    u, v = dx * np.cos(ang) + dy * np.sin(ang), -dx * np.sin(ang) + dy * np.cos(ang)
    r = np.sqrt((u / max(e._w, 1e-6)) ** 2 + (v / max(e._h, 1e-6)) ** 2)
    return float(np.mean(np.abs(r - 1)))


def _edge_candidate(pts: np.ndarray, edges_dil: np.ndarray, H: int, W: int) -> Ellipse | None:
    (cx, cy), (w, h), ang = cv2.fitEllipse(pts.reshape(-1, 1, 2))
    a, b = max(w, h) / 2, min(w, h) / 2
    if b <= 0 or b / a < MIN_AXIS_RATIO:
        return None
    rel = np.pi * a * b / (H * W)
    if not (MIN_PLATE_REL <= rel <= MAX_PLATE_REL):
        return None
    e = Ellipse(cx, cy, a, b, ang, _w=w / 2, _h=h / 2)
    e.fit_err = _fit_err(pts.astype(np.float64), e)
    if e.fit_err > MAX_FIT_ERR:
        return None
    e.support = _support(edges_dil, e)
    if e.support < SUPPORT_MIN:
        return None
    centrality = 1 - np.hypot((cx - W / 2) / W, (cy - H / 2) / H)
    e.score = e.support * (rel**0.5) * centrality
    return e


def find_plate(img_bgr: np.ndarray, return_all: bool = False):
    """En iyi tabak elipsi (orijinal görüntü koordinatlarında) ya da None."""
    small, s = _resize(img_bgr)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = _edges(gray)
    edges_dil = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    H, W = gray.shape
    contours, _ = cv2.findContours(cv2.dilate(edges, np.ones((3, 3), np.uint8)), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cands: list[Ellipse] = []
    for c in contours:
        if len(c) < 40 or _rect_fill(c) > MAX_RECT_FILL:
            continue
        pts = c[:, 0, :]
        # Tüm kontur + yay parçaları: tabağa değen peçete/ekmek/bardak konturu elips olmaktan çıkarır, ama tabak
        # kenarının bir yayı yine elips verir. Her öneri kenar desteğiyle (çevrenin kenarda olma oranı) doğrulanır.
        for seg in _arc_segments(pts):
            e = _edge_candidate(seg, edges_dil, H, W)
            if e is not None:
                cands.append(e)
    cands += _region_candidates(small)
    cands = _dedupe(sorted(cands, key=lambda e: -e.score))
    out = [e.scaled(1 / s) for e in cands]
    if return_all:
        return out
    return out[0] if out else None


def _dedupe(cands: list[Ellipse]) -> list[Ellipse]:
    keep: list[Ellipse] = []
    for e in cands:
        if all(abs(e.cx - k.cx) + abs(e.cy - k.cy) > 0.1 * k.a or abs(e.a - k.a) > 0.1 * k.a for k in keep):
            keep.append(e)
    return keep


MULTI_REL_SCORE = 0.5  # çoklu tabak (#36): ek tabağın puanı en iyinin en az bu kadarı
MULTI_REL_AREA = 0.15  # ve alanı en iyinin en az bu kadarı (bardak altlığı, kaşık kıvrımı vb. elenir)
MAX_PLATES = 4


def _inside(e: Ellipse, x: float, y: float) -> bool:
    ang = np.radians(e.angle)
    dx, dy = x - e.cx, y - e.cy
    u, v = dx * np.cos(ang) + dy * np.sin(ang), -dx * np.sin(ang) + dy * np.cos(ang)
    return (u / max(e._w, 1e-6)) ** 2 + (v / max(e._h, 1e-6)) ** 2 <= 1


def select_plates(cands: list[Ellipse]) -> list[Ellipse]:
    """#36: puana göre sıralı adaylardan birbirinden ayrı kaplar. İlki her zaman en iyi aday (tek tabaklı akışla
    aynı). Ek aday, puanı ve alanı yeterliyse ve seçilenlerle iç içe değilse (merkezi diğerinin içinde değil) alınır:
    kasenin iç çeperi ve aynı tabağın ikinci elipsi böylece elenir."""
    out: list[Ellipse] = []
    for e in cands:
        if len(out) >= MAX_PLATES:
            break
        if out and (e.score < MULTI_REL_SCORE * out[0].score or e.area < MULTI_REL_AREA * out[0].area):
            continue
        if any(_inside(k, e.cx, e.cy) or _inside(e, k.cx, k.cy) for k in out):
            continue
        out.append(e)
    return out


def plate_box(e: Ellipse, H: int, W: int, margin: float = 0.08) -> tuple[int, int, int, int]:
    """Elipsi saran eksen hizalı kutu (x0, y0, x1, y1), her yana çapın [margin] katı pay; görüntüye kırpılmış.
    Uygulama bu kutuyu kırpıp M1'e verir (her kaptaki yemek ayrı sınıflandırılır)."""
    ang = np.radians(e.angle)
    hw = np.hypot(e._w * np.cos(ang), e._h * np.sin(ang))
    hh = np.hypot(e._w * np.sin(ang), e._h * np.cos(ang))
    pad = margin * 2 * e.a
    x0, x1 = int(np.floor(e.cx - hw - pad)), int(np.ceil(e.cx + hw + pad))
    y0, y1 = int(np.floor(e.cy - hh - pad)), int(np.ceil(e.cy + hh + pad))
    return max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)


def _inner_rim(cands: list[Ellipse], plate: Ellipse, img_bgr: np.ndarray) -> Ellipse | None:
    """Tabakla eş merkezli, belirgin biçimde küçük ikinci elips = kase iç çeperi. Yuvarlak yemek (simit, domates)
    de böyle bir elips verir; ayırt etmek için: çeperde iki yanın rengi aynıdır (aynı malzeme), yemekte değildir."""
    small, s = _resize(img_bgr, MASK_SIDE)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32) * np.array([L_WEIGHT, 1, 1], np.float32)
    for e in cands:
        if e is plate:
            continue
        if np.hypot(e.cx - plate.cx, e.cy - plate.cy) < 0.08 * plate.a and 0.55 < e.a / plate.a < 0.88:
            es = e.scaled(s)
            m_in = (_ellipse_mask(small.shape, es, 0.97) > 0) & ~(_ellipse_mask(small.shape, es, 0.88) > 0)
            m_out = (_ellipse_mask(small.shape, es, 1.12) > 0) & ~(_ellipse_mask(small.shape, es, 1.03) > 0)
            if m_in.any() and m_out.any():
                d = np.linalg.norm(np.median(lab[m_in], 0) - np.median(lab[m_out], 0))
                if d < RIM_SAME_THR:
                    return e
    return None


def tilt_deg(e: Ellipse) -> float:
    return float(np.degrees(np.arccos(np.clip(e.b / e.a, 0, 1))))


def _local_std(gray: np.ndarray, k: int = 7) -> np.ndarray:
    g = gray.astype(np.float32)
    m = cv2.blur(g, (k, k))
    return np.sqrt(np.maximum(cv2.blur(g * g, (k, k)) - m * m, 0))


def _grabcut(small: np.ndarray, gc: np.ndarray, iters: int) -> np.ndarray:
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    # GrabCut GMM'leri cv::theRNG ile başlatır. Python'da tekrarlanabilirlik için tohumlanır; Dart'ta (opencv_dart)
    # tohum ayarlanamıyor → iki taraf GrabCut'ta birkaç piksel ayrışabilir, golden test bu yüzden toleranslı.
    cv2.setRNGSeed(0)
    try:
        cv2.grabCut(small, gc, None, bgd, fgd, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        pass
    m = np.isin(gc, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab_, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:  # küçük kırıntıları at (en büyük bileşenin %3'ünden küçükler)
        big = stats[1:, cv2.CC_STAT_AREA].max()
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 0.03 * big:
                m[lab_ == i] = 0
    return m


def food_mask(img_bgr: np.ndarray, plate: Ellipse | None, iters: int = 3) -> np.ndarray:
    """uint8 {0,1} maske, orijinal çözünürlükte. Tabak yoksa merkez dikdörtgenle GrabCut.

    Tohumlar (tabak varsa), referans = tabak kenar halkasının Lab rengi:
      yemek ⇐ renkçe uzak (katı eşik; parlaklık az sayılır → gölge dışarıda)
              ya da parlaklık+renkçe uzak VE dokulu (koyu yemek: üzüm; gölge pürüzsüzdür)
    GrabCut sonrası maske tabağın %1'inden küçükse (beyaz tabakta beyaz yemek): esnek eşikle bir kez daha."""
    small, s = _resize(img_bgr, MASK_SIDE)
    H, W = small.shape[:2]
    if plate is None:
        gc = np.full((H, W), cv2.GC_PR_BGD, np.uint8)
        gc[H // 6 : 5 * H // 6, W // 6 : 5 * W // 6] = cv2.GC_PR_FGD
        gc[: H // 20], gc[-H // 20 :], gc[:, : W // 20], gc[:, -W // 20 :] = (cv2.GC_BGD,) * 4
        m = _grabcut(small, gc, iters)
        return cv2.resize(m, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

    p = plate.scaled(s)
    inner = _ellipse_mask(small.shape, p, RIM_IN) > 0
    ring = (_ellipse_mask(small.shape, p, RIM_OUT) > 0) & ~inner
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = np.median(lab[ring], axis=0) if ring.any() else lab[inner].mean(0)
    tex = _local_std(lab[..., 0])

    def dist_thr(lw: float, floor: float):
        d = np.linalg.norm((lab - ref) * np.array([lw, 1, 1], np.float32), axis=2)
        d_in = np.clip(d[inner], 0, 255).astype(np.uint8) if inner.any() else np.zeros(1, np.uint8)
        t, _ = cv2.threshold(d_in.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return d, max(t, floor)

    d_c, t_c = dist_thr(L_WEIGHT, COLOR_THR_MIN)
    d_l, t_l = dist_thr(L_WEIGHT_LENIENT, COLOR_THR_MIN_LENIENT)
    plate_px = max(int(inner.sum()), 1)

    def run(fg: np.ndarray, sure: np.ndarray) -> np.ndarray:
        gc = np.full((H, W), cv2.GC_BGD, np.uint8)
        gc[_ellipse_mask(small.shape, p, 0.98) > 0] = cv2.GC_PR_BGD
        gc[inner & fg] = cv2.GC_PR_FGD
        gc[inner & sure] = cv2.GC_FGD
        gc[ring & (d_c < t_c * 0.5)] = cv2.GC_BGD
        if not (inner & fg).any():
            return np.zeros((H, W), np.uint8)
        return _grabcut(small, gc, iters)

    m = run((d_c > t_c) | ((d_l > t_l) & (tex > TEX_THR)), d_c > 2 * t_c)
    if m.sum() < 0.01 * plate_px:  # katı yol ~boş: yemek tabakla aynı renkte
        m = run(d_l > t_l, d_l > 2 * t_l)
    return cv2.resize(m, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)


def rectify(img: np.ndarray, e: Ellipse) -> tuple[np.ndarray, np.ndarray]:
    """Elipsi daireye çeviren affine dönüşüm (görselleştirme için)."""
    ang = np.radians(e.angle)
    R = np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])  # w eksenini x'e hizala
    S = np.diag([e.a / e._w if e._w else 1, e.a / e._h if e._h else 1])
    A = R.T @ S @ R
    t = np.array([e.cx, e.cy]) - A @ np.array([e.cx, e.cy])
    M = np.hstack([A, t[:, None]]).astype(np.float32)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0])), M


def extract(
    img_bgr: np.ndarray, plate_diameter_cm: float = 26.0, diameter_source: str = "default", return_debug: bool = False
):
    """contracts/geometry_features.schema.json'a uyan sözlük. Tabak bulunamazsa hata vermez, plate_found=False.
    return_debug=True: (özellikler, {"mask", "plate", "candidates", "food_rel_size"}) — #21 ve görselleştirme için."""
    t0 = time.perf_counter()
    H, W = img_bgr.shape[:2]
    out = {
        "schema_version": 1,
        "plate_found": False,
        "container": "none",
        "ellipse": None,
        "log_area_ratio": None,
        "plate_rel_size": None,
        "tilt_deg": None,
        "plate_diameter_cm": plate_diameter_cm,
        "diameter_source": diameter_source,
    }
    cands = find_plate(img_bgr, return_all=True)
    plate = cands[0] if cands else None
    m = food_mask(img_bgr, plate)
    food_px = float(m.sum())
    if plate is not None:
        out.update(
            plate_found=True,
            container="bowl" if _inner_rim(cands, plate, img_bgr) is not None else "plate",
            ellipse={"cx": plate.cx, "cy": plate.cy, "a": plate.a, "b": plate.b, "angle_deg": plate.angle},
            log_area_ratio=float(np.log(max(food_px, 1.0) / plate.area)),
            plate_rel_size=plate.area / (H * W),
            tilt_deg=tilt_deg(plate),
        )
    out["latency_ms"] = (time.perf_counter() - t0) * 1000
    if return_debug:
        return out, {"mask": m, "plate": plate, "candidates": cands, "food_rel_size": food_px / (H * W)}
    return out


def extract_plates(img_bgr: np.ndarray, cands: list[Ellipse] | None = None) -> list[dict]:
    """#36: görüntüdeki her ayrı kap için geometri; ilki [extract]'ın tabağı. Her öğe: ellipse, box (x0, y0, x1, y1;
    M1 için kırpma), container, log_area_ratio, plate_rel_size, tilt_deg. Tabak yoksa boş liste."""
    H, W = img_bgr.shape[:2]
    if cands is None:
        cands = find_plate(img_bgr, return_all=True)
    out = []
    for p in select_plates(cands):
        m = food_mask(img_bgr, p)
        out.append(
            {
                "ellipse": {"cx": p.cx, "cy": p.cy, "a": p.a, "b": p.b, "angle_deg": p.angle},
                "box": plate_box(p, H, W),
                "container": "bowl" if _inner_rim(cands, p, img_bgr) is not None else "plate",
                "log_area_ratio": float(np.log(max(float(m.sum()), 1.0) / p.area)),
                "plate_rel_size": p.area / (H * W),
                "tilt_deg": tilt_deg(p),
            }
        )
    return out


def draw_debug(img_bgr: np.ndarray, feats: dict, dbg: dict) -> np.ndarray:
    vis = img_bgr.copy()
    m = dbg["mask"].astype(bool)
    vis[m] = (0.5 * vis[m] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    for i, e in enumerate(dbg["candidates"][:4]):
        cv2.ellipse(vis, e.cv(), (0, 255, 0) if i == 0 else (200, 200, 0), 3 if i == 0 else 1, cv2.LINE_AA)
    txt = (
        f"{feats['container']} tilt={feats['tilt_deg']:.0f} logA={feats['log_area_ratio']:.2f}"
        if feats["plate_found"]
        else f"tabak yok food_rel={dbg['food_rel_size']:.2f}"
    )
    cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return vis


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="M2'yi kendi fotoğraflarında dene")
    ap.add_argument("paths", nargs="+", help="görüntü dosyaları ya da klasörler")
    ap.add_argument("--out", default="runs/m2_debug")
    ap.add_argument("--plate-cm", type=float, default=26.0)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for p in map(Path, a.paths):
        files += sorted(q for q in p.rglob("*") if q.suffix.lower() in (".jpg", ".jpeg", ".png")) if p.is_dir() else [p]
    rows = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"okunamadı: {f}")
            continue
        feats, dbg = extract(img, plate_diameter_cm=a.plate_cm, return_debug=True)
        vis = draw_debug(img, feats, dbg)
        s = 900 / max(vis.shape[:2])
        cv2.imwrite(str(out / f"{f.stem}_m2.jpg"), cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
        rows.append(
            {
                "file": str(f),
                **{k: feats[k] for k in ("plate_found", "container", "tilt_deg", "log_area_ratio")},
                "food_rel_size": dbg["food_rel_size"],
                "ms": round(feats["latency_ms"], 1),
            }
        )
        print(json.dumps(rows[-1], ensure_ascii=False))
    (out / "summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"→ {out}  (tabak bulundu: {sum(r['plate_found'] for r in rows)}/{len(rows)})")


if __name__ == "__main__":
    main()
