r"""粗糙度样本比对：把视野分成若干纹理区，每区报「最接近哪个参考样块」。

**这不是粗糙度计。** 它不输出 Ra，只回答两件事：
    1) 这块视野里有几个纹理不同的区域；
    2) 每个区域最像参考库里的哪一块、距离多少、是否超出已知范围。

设计边界（`docs/粗糙度样本比对计划.md`）：
    - 不训练、不接分类器、不加第三方依赖（只用 cv2 + numpy）。
    - 参考库是人可读的 JSON（`models/roughness_refs.json`），不是二进制。
    - 与 `RingResult` / `ThicknessResult` 分开，不进尺寸测量的结果链。

流程：
    256px 网格 → 每格算「纹理尺度形状」→ 相邻且相似的格长成一个区
    → 每个区在 512px 窗口上量刀纹间距 → 与参考库做最近邻。

口径（重要）：
    - **间距/尺度**是几何量，跨采集条件较稳；**幅度类**（rel_*）只在曝光/亮度
      与参考库基线匹配时才参与距离。
    - **方向只显示、不参与距离**：参考库里样块朝向本来就不统一（有的水平有的竖直），
      拿它算距离会把「摆向」当成「工艺」。
"""
import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

REF_PATH = Path("models/roughness_refs.json")
DEBUG_DIR = Path("debug")
DEBUG_JPG = DEBUG_DIR / "roughness_debug.jpg"

# 尺度形状特征：用于分区（跨光照较稳）
SEG_FEATURES = ("log_s5_s45", "log_s15_s85")
# 幅度特征：只在采集条件匹配时进距离
PHOTO_FEATURES = ("rel_s15", "rel_g50", "rel_g99")
# 进距离的全部特征（log_pitch 视纹理强弱可能缺席）
ALL_FEATURES = ("log_pitch",) + SEG_FEATURES + PHOTO_FEATURES

DEFAULT_CFG = {
    "cell_px": 256,          # 分区网格
    "min_cells": 3,          # 小于这个格数的区域当碎片，不列
    "hp_ks": 81,             # 高通核（去照明梯度）
    "scales": (5, 15, 45, 85),
    "window_px": 512,        # 量间距的窗口
    "fft_pad": 1024,         # 零填充，提高频率分辨率
    "mean_min": 12.0,        # 低于这个亮度当背景
    "sat_max": 0.01,         # 削顶像素占比上限
    "min_rel_s15": 0.02,     # 纹理太弱的格丢掉（S15/均值）
    "prom_min": 30.0,        # 间距峰的显著性下限
    "merge_tol_s1": 0.12,    # 分区时 log(S5/S45) 的容差
    "merge_tol_s2": 0.12,    # 分区时 log(S15/S85) 的容差
    "merge_d": 1.0,
    "merge_frag_d": 2.0,     # 小碎片并进相邻大区的距离上限（光照梯度造成的过分割）
    "pitch_min_px": 6.0,
    "pitch_max_px": 220.0,
    "mm_per_px": 0.00617,    # 0.3x 远心（与顶视 rig.json 不是同一个数）
    "t_same": 5.0,           # 判定阈值（provisional，可被 JSON 覆盖）
    "t_diff": 10.0,
    "refs_path": str(REF_PATH),
    # 参考库缺 noise 时的兜底（单位：该特征的标准差）
    # 这些是“换位置/换装夹/曲面法向变化”后的真实抖动，不是三帧连拍噪声。
    # 连拍噪声只有 0.0001 量级，拿它当尺度会让局部光照把距离带飞（2026-11-18 踩过）。
    "noise_default": {
        "log_pitch": 0.03,
        "log_s5_s45": 0.06,
        "log_s15_s85": 0.06,
        "rel_s15": 0.04,
        "rel_g50": 0.04,
        "rel_g99": 0.06,
    },
}

# 8 组样本的记录帧（用于 --rebuild-refs）。帧不在库里，只有本机有；
# 缺帧会跳过并告警，不影响已有 JSON。
SAMPLES = [
    ("T6.3", "车", 6.3, 36889, "2026-11-04",
     ["capture_single_20261104_120038.jpg", "capture_single_20261104_120341.jpg",
      "capture_single_20261104_120347.jpg"]),
    ("T3.2", "车", 3.2, 39636, "2026-11-04",
     ["capture_single_20261104_122109.jpg", "capture_single_20261104_122116.jpg",
      "capture_single_20261104_122122.jpg"]),
    ("T1.6", "车", 1.6, 134653, "2026-11-16",
     ["capture_single_20261116_204559.jpg", "capture_single_20261116_204605.jpg",
      "capture_single_20261116_204611.jpg"]),
    ("T0.8", "车", 0.8, 150000, "2026-11-17",
     ["capture_single_20261117_064536.jpg", "capture_single_20261117_064543.jpg",
      "capture_single_20261117_064549.jpg"]),
    ("P6.3", "刨", 6.3, 150000, "2026-11-17",
     ["capture_single_20261117_195544.jpg", "capture_single_20261117_195550.jpg",
      "capture_single_20261117_195556.jpg"]),
    ("P3.2", "刨", 3.2, 200000, "2026-11-17",
     ["capture_single_20261117_195935.jpg", "capture_single_20261117_195940.jpg",
      "capture_single_20261117_195946.jpg"]),
    ("P1.6", "刨", 1.6, 200000, "2026-11-17",
     ["capture_single_20261117_200312.jpg", "capture_single_20261117_200318.jpg",
      "capture_single_20261117_200324.jpg"]),
    ("P0.8", "刨", 0.8, 200000, "2026-11-17",
     ["capture_single_20261117_201233.jpg", "capture_single_20261117_201239.jpg",
      "capture_single_20261117_201245.jpg"]),
]

_ANN_CACHE = {}


# ---------------- 基础特征 ----------------

def _cfg(overrides: Optional[dict] = None) -> dict:
    cfg = dict(DEFAULT_CFG)
    if overrides:
        cfg.update(overrides)
    return cfg


def _local_std(n: np.ndarray, w: int) -> float:
    """逐点局部方差再平均：sqrt(mean(m2 - m*m))。

    **不要写成 sqrt(mean(m2) - mean(m)**2)**——那等于整幅全局方差，对窗口大小
    几乎不敏感（2026-11-04 踩过，见计划文档 §10.3）。
    """
    m = cv2.blur(n, (w, w))
    m2 = cv2.blur(n * n, (w, w))
    return float(np.sqrt(np.maximum((m2 - m * m).mean(), 0.0)))


def _highpass(cell: np.ndarray, ks: int) -> np.ndarray:
    """去照明梯度：减去大尺度背景。返回 float32。"""
    c = np.ascontiguousarray(cell, dtype=np.float32)
    return (c - cv2.blur(c, (ks, ks))).astype(np.float32)


def cell_feat(cell: np.ndarray, cfg: dict) -> dict:
    """单个网格的纹理特征。便宜、可网格化（不含 FFT）。"""
    c = np.ascontiguousarray(cell, dtype=np.float32)
    mu = float(c.mean())
    sat = float((np.asarray(cell) >= 250).mean())
    n = _highpass(np.asarray(cell), cfg["hp_ks"])
    s = [_local_std(n, int(w)) for w in cfg["scales"]]
    s = [max(v, 1e-9) for v in s]
    gx = cv2.Sobel(n, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(n, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    mag = np.hypot(gx, gy)
    p50, _, p99 = np.percentile(mag, [50, 90, 99])
    safe = max(mu, 1e-6)
    return {
        "mean": mu,
        "sat": sat,
        "log_s5_s45": float(np.log(s[0] / s[2])),
        "log_s15_s85": float(np.log(s[1] / s[3])),
        "rel_s15": float(s[1] / safe),
        "rel_g50": float(p50 / safe),
        "rel_g99": float(p99 / safe),
    }


def _annulus(npad: int, window: int) -> np.ndarray:
    key = (npad, window)
    if key not in _ANN_CACHE:
        cc = npad // 2
        yy, xx = np.mgrid[0:npad, 0:npad]
        rr = np.hypot(yy - cc, xx - cc)
        _ANN_CACHE[key] = (rr > npad / window * 4) & (rr < npad / window * (window // 4))
    return _ANN_CACHE[key]


def pitch_feat(gray: np.ndarray, cfg: dict) -> dict:
    """在给定窗口上量刀纹间距（零填充 FFT，取主峰；同时给次峰与显著性）。"""
    win = int(cfg["window_px"])
    npad = int(cfg["fft_pad"])
    c = np.ascontiguousarray(gray, dtype=np.float32)
    if c.shape[0] < 16 or c.shape[1] < 16:
        return {"pitch_px": None, "prom": 0.0, "direction": None, "pitch2_px": None,
                "note": "窗口太小"}
    n = _highpass(gray, cfg["hp_ks"])
    h = np.hanning(c.shape[0]).astype(np.float32)
    w = np.hanning(c.shape[1]).astype(np.float32)
    n = n * np.outer(h, w).astype(np.float32)
    F = np.fft.fftshift(np.abs(np.fft.fft2(n, s=(npad, npad))))
    ann = _annulus(npad, win)
    Fw = F * ann
    mx = float(Fw.max())
    if mx <= 0:
        return {"pitch_px": None, "prom": 0.0, "direction": None, "pitch2_px": None,
                "note": "无频谱"}
    prom = mx / max(float(np.median(Fw[ann])), 1e-9)
    cc = npad // 2
    i = int(np.argmax(Fw))
    py, px = divmod(i, npad)
    r = float(np.hypot(py - cc, px - cc))
    if r <= 0:
        return {"pitch_px": None, "prom": prom, "direction": None, "pitch2_px": None,
                "note": "峰在直流"}
    pitch = npad / r
    direction = float((np.degrees(np.arctan2(py - cc, px - cc)) + 180.0) % 180.0)
    F2 = Fw.copy()
    for qy, qx in ((py, px), (2 * cc - py, 2 * cc - px)):
        F2[max(qy - 8, 0):qy + 9, max(qx - 8, 0):qx + 9] = 0
    i2 = int(np.argmax(F2))
    r2 = float(np.hypot(i2 // npad - cc, i2 % npad - cc))
    pitch2 = npad / r2 if r2 > 0 else None
    return {"pitch_px": float(pitch), "prom": float(prom),
            "direction": direction, "pitch2_px": pitch2, "note": ""}


def _window_around(gray: np.ndarray, cx: float, cy: float, win: int):
    H, W = gray.shape
    win = int(min(win, H, W))
    x0 = int(np.clip(cx - win / 2, 0, max(W - win, 0)))
    y0 = int(np.clip(cy - win / 2, 0, max(H - win, 0)))
    return gray[y0:y0 + win, x0:x0 + win], (x0, y0, win, win)


# ---------------- 分区 ----------------

def _seg_dist(f: dict, ref: np.ndarray, cfg: dict) -> float:
    d1 = (f["log_s5_s45"] - ref[0]) / cfg["merge_tol_s1"]
    d2 = (f["log_s15_s85"] - ref[1]) / cfg["merge_tol_s2"]
    return float(np.hypot(d1, d2))


def segment(gray: np.ndarray, cfg: dict):
    """网格 → 区域生长。返回 (fragments, cells, n_cells, n_valid)。"""
    cs = int(cfg["cell_px"])
    H, W = gray.shape
    ny, nx = H // cs, W // cs
    cells = {}
    for iy in range(ny):
        for ix in range(nx):
            cell = gray[iy * cs:(iy + 1) * cs, ix * cs:(ix + 1) * cs]
            f = cell_feat(cell, cfg)
            if f["mean"] < cfg["mean_min"] or f["sat"] > cfg["sat_max"]:
                continue
            if f["rel_s15"] < cfg["min_rel_s15"]:
                continue
            cells[(ix, iy)] = f

    labels = {}
    groups = []
    for key in sorted(cells):
        if key in labels:
            continue
        gid = len(groups)
        labels[key] = gid
        members = []
        acc = np.zeros(2, dtype=np.float64)
        stack = [key]
        while stack:
            k = stack.pop()
            members.append(k)
            f = cells[k]
            acc += np.array([f["log_s5_s45"], f["log_s15_s85"]])
            ref = acc / len(members)
            ix, iy = k
            for nb in ((ix + 1, iy), (ix - 1, iy), (ix, iy + 1), (ix, iy - 1)):
                if nb in labels or nb not in cells:
                    continue
                if _seg_dist(cells[nb], ref, cfg) <= cfg["merge_d"]:
                    labels[nb] = gid
                    stack.append(nb)
        groups.append(members)

    # 碎片合并：小区域若与相邻大区纹理接近，就并进去。
    # 目的：压掉光照梯度/噪声造成的过分割，同时保留真正不同的纹理区。
    membersets = [set(g) for g in groups]
    sizes = [len(g) for g in groups]
    max_size = max(sizes) if sizes else 0
    medians = [np.array([np.median([cells[m]["log_s5_s45"] for m in g]),
                         np.median([cells[m]["log_s15_s85"] for m in g])])
               for g in groups]
    for gi in sorted(range(len(groups)), key=lambda i: sizes[i]):
        if not groups[gi]:
            continue
        if sizes[gi] >= max(int(cfg["min_cells"]), 0.15 * max_size):
            continue
        adj = set()
        for (ix, iy) in groups[gi]:
            for nb in ((ix + 1, iy), (ix - 1, iy), (ix, iy + 1), (ix, iy - 1)):
                for gj in range(len(groups)):
                    if gj != gi and groups[gj] and nb in membersets[gj]:
                        adj.add(gj)
        best = None
        for gj in adj:
            d = float(np.hypot((medians[gi][0] - medians[gj][0]) / cfg["merge_tol_s1"],
                               (medians[gi][1] - medians[gj][1]) / cfg["merge_tol_s2"]))
            if d <= cfg["merge_frag_d"] and (best is None or d < best[0]):
                best = (d, gj)
        if best is not None:
            gj = best[1]
            groups[gj].extend(groups[gi])
            membersets[gj] |= membersets[gi]
            sizes[gj] += sizes[gi]
            groups[gi] = []
            sizes[gi] = 0
            medians[gj] = np.array([
                np.median([cells[m]["log_s5_s45"] for m in groups[gj]]),
                np.median([cells[m]["log_s15_s85"] for m in groups[gj]])])

    min_cells = int(cfg["min_cells"])
    regions = []
    fragments = 0
    for members in groups:
        if not members:
            continue
        if len(members) < min_cells:
            fragments += 1
            continue
        ix0 = min(k[0] for k in members) * cs
        iy0 = min(k[1] for k in members) * cs
        ix1 = (max(k[0] for k in members) + 1) * cs
        iy1 = (max(k[1] for k in members) + 1) * cs
        feats = {k: np.array([cells[m][k] for m in members]) for k in cells[members[0]]}
        agg = {k: float(np.median(v)) for k, v in feats.items()}
        regions.append({
            "cells": members,
            "bbox": (ix0, iy0, ix1 - ix0, iy1 - iy0),
            "features": agg,
            "n_cells": len(members),
        })
    regions.sort(key=lambda r: r["n_cells"], reverse=True)
    return regions, cells, len(cells), fragments


# ---------------- 参考库 ----------------

def load_refs(path: Optional[str] = None) -> dict:
    p = Path(path or REF_PATH)
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_refs(refs: dict, path: Optional[str] = None) -> Path:
    p = Path(path or REF_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(refs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def _sample_feature(gray: np.ndarray, cfg: dict):
    """一帧 → 一个样本特征。

    口径必须与 `analyze` 完全一致：取**最大区域**的特征，并在该区中心量间距。
    2026-11-18 踩过：建库用全幅中位、分析用最大区域，T0.8 因此认成了 T1.6。
    """
    regions, cells, n_valid, _ = segment(gray, cfg)
    if not regions:
        return None
    r = regions[0]
    agg = dict(r["features"])
    x, y, w, h = r["bbox"]
    win, _ = _window_around(gray, x + w / 2.0, y + h / 2.0, cfg["window_px"])
    pf = pitch_feat(win, cfg)
    if pf["pitch_px"] and pf["prom"] >= cfg["prom_min"]:
        agg["pitch_px"] = float(pf["pitch_px"])
        agg["log_pitch"] = float(np.log(pf["pitch_px"]))
    else:
        agg["pitch_px"] = None
        agg["log_pitch"] = None
    return agg


def build_refs(cfg: Optional[dict] = None, samples=None, captures_dir: str = "data/captures"):
    """用记录帧重建参考库。缺帧跳过并告警。"""
    cfg = _cfg(cfg)
    samples = samples or SAMPLES
    base = Path(captures_dir)
    entries = []
    noises = []
    for sid, process, ra, exposure, date, files in samples:
        per_frame = []
        means = []
        for name in files:
            p = base / name
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if g is None:
                print(f"[refs] 跳过缺失帧 {p}")
                continue
            f = _sample_feature(g, cfg)
            if f is None:
                continue
            per_frame.append(f)
            means.append(float(g.mean()))
        if not per_frame:
            print(f"[refs] {sid} 没有可用帧，跳过")
            continue
        keys = [k for k in per_frame[0] if k != "n_windows"]
        feat = {}
        noise = {}
        for k in keys:
            vals = [f[k] for f in per_frame if f.get(k) is not None]
            if not vals:
                feat[k] = None
                continue
            feat[k] = float(np.median(vals))
            if len(vals) >= 2:
                noise[k] = float(np.std(vals, ddof=1))
        entries.append({
            "id": sid,
            "process": process,
            "ra": ra,
            "condition": {
                "date": date,
                "exposure_us": exposure,
                "mean": float(np.median(means)),
                "lens": "0.3x",
            },
            "features": feat,
            "_noise": noise,
            "source": files,
        })
        noises.append(noise)
    if not entries:
        raise SystemExit("没有可用样本帧，无法建库（cwd 是否在 vision-roughness/？）")

    noise = {}
    for k in ALL_FEATURES:
        vals = [n[k] for n in noises if k in n]
        raw = float(np.median(vals)) if vals else 0.0
        # 三帧连拍的噪声小到 0.0001，直接拿它当尺度会让所有距离都爆表。
        # 用 noise_default 当“重复性地板”：它代表换位置/换装夹后的真实抖动。
        noise[k] = max(raw, cfg["noise_default"][k])
    base_exp = float(np.median([e["condition"]["exposure_us"] for e in entries]))
    base_mean = float(np.median([e["condition"]["mean"] for e in entries]))
    return {
        "schema": 1,
        "note": "粗糙度样本比对参考库：只存特征，不存图片；不是 Ra 标定表。",
        "lens": {"name": "0.3x telecentric", "mm_per_px": cfg["mm_per_px"]},
        "features": list(ALL_FEATURES),
        "noise": noise,
        "condition_baseline": {
            "exposure_us": base_exp,
            "mean": base_mean,
            "lens": "0.3x",
            "_note": "曝光差 >30% 或亮度差 >25% 视为条件不符，只用几何+尺度特征",
        },
        "thresholds": {
            "t_same": cfg["t_same"],
            "t_diff": cfg["t_diff"],
            "_status": "provisional",
            "_note": "按 8 块样本的帧噪声与最近邻距离粗定，补光重拍后要重标。",
        },
        "refs": entries,
    }


# ---------------- 匹配 ----------------

def _condition_same(refs: dict, condition: Optional[dict]):
    base = refs.get("condition_baseline") or {}
    if not base or not condition:
        return True, []
    why = []
    be, bm = base.get("exposure_us"), base.get("mean")
    ce, cm = condition.get("exposure_us"), condition.get("mean")
    if be and ce and abs(float(np.log(max(ce, 1.0) / max(be, 1.0)))) > np.log(1.3):
        why.append(f"曝光 {ce:.0f}us vs 基线 {be:.0f}us")
    if bm and cm and abs(float(cm) - float(bm)) / max(float(bm), 1e-6) > 0.25:
        why.append(f"亮度 {cm:.0f} vs 基线 {bm:.0f}")
    return (len(why) == 0), why


def match_region(features: dict, refs: dict, cfg: dict, same_cond: bool):
    """一个区域 → 最近邻/次近邻/距离/档位。"""
    noise = dict(cfg["noise_default"])
    noise.update(refs.get("noise") or {})
    keys = list(SEG_FEATURES)
    if features.get("log_pitch") is not None:
        keys = ["log_pitch"] + keys
    if same_cond:
        keys += list(PHOTO_FEATURES)

    cand = []
    for r in refs.get("refs") or []:
        fv = r.get("features") or {}
        d2 = 0.0
        used = 0
        for k in keys:
            a, b = features.get(k), fv.get(k)
            if a is None or b is None:
                continue
            d2 += ((a - b) / max(noise.get(k, 0.02), 1e-6)) ** 2
            used += 1
        if used == 0:
            continue
        cand.append((float(np.sqrt(d2)), r, used))
    if not cand:
        return {"nearest": None, "second": None, "distance": None,
                "tier": "未知", "note": "参考库为空或特征都对不上"}
    cand.sort(key=lambda t: t[0])
    d1, r1, used = cand[0]
    d2v, r2, _ = cand[1] if len(cand) > 1 else (float("inf"), None, 0)
    t_same = float((refs.get("thresholds") or {}).get("t_same", cfg["t_same"]))
    t_diff = float((refs.get("thresholds") or {}).get("t_diff", cfg["t_diff"]))
    if d1 <= t_same and (d2v - d1) > 0.25 * max(d1, 1e-6):
        tier = "同类"
    elif d1 <= t_diff:
        tier = "中间需人工"
    else:
        tier = "未知"
    note = ""
    # 只有“已经进入可判范围”时，次近邻太近才值得提示；远处两个都够不着不算歧义
    if np.isfinite(d2v) and d1 <= t_diff and (d2v - d1) < 0.2 * max(d1, 1e-6):
        note = "两个参考一样近"
    if used < len(keys):
        note = (note + "；" if note else "") + f"缺 {len(keys) - used} 个特征"
    return {"nearest": r1, "second": r2, "distance": d1,
            "distance2": d2v, "tier": tier, "note": note, "used": used}


# ---------------- 结果 ----------------

@dataclass
class RoughnessRegion:
    rid: int
    n_cells: int
    bbox: tuple
    pitch_px: Optional[float]
    pitch_um: Optional[float]
    direction_deg: Optional[float]
    prominence: float
    features: dict
    nearest_id: str = ""
    nearest_ra: Optional[float] = None
    distance: Optional[float] = None
    distance2: Optional[float] = None
    second_id: str = ""
    tier: str = "未知"
    note: str = ""
    cells: list = field(default_factory=list)


@dataclass
class RoughnessResult:
    ok: bool
    note: str
    regions: list
    n_cells: int
    n_valid: int
    n_fragments: int
    condition: dict
    same_cond: bool
    warnings: list
    mm_per_px: float
    cell_px: int
    lines: list
    debug_img: Optional[np.ndarray] = None
    debug_jpg: Optional[Path] = None
    report_txt: Optional[Path] = None
    timestamp: datetime = field(default_factory=datetime.now)
    src_desc: str = ""


def analyze(gray: np.ndarray, refs: Optional[dict] = None, cfg: Optional[dict] = None,
            condition: Optional[dict] = None, src_desc: str = "") -> RoughnessResult:
    cfg = _cfg(cfg)
    refs = refs if refs is not None else load_refs(cfg["refs_path"])
    same_cond, cond_why = _condition_same(refs, condition)
    rough, cells, n_valid, n_frag = segment(gray, cfg)

    warnings = []
    mean = float(np.mean(gray))
    sat = float((gray >= 250).mean())
    if mean < 60:
        warnings.append(f"画面偏暗（均值 {mean:.0f}），幅度特征不可信")
    if sat > 0.005:
        warnings.append(f"高光削顶 {sat * 100:.1f}%")
    if not same_cond:
        warnings.append("采集条件与参考库基线不符（" + "；".join(cond_why) + "），只用几何+尺度特征")
    if not refs.get("refs"):
        warnings.append(f"参考库为空：{cfg['refs_path']}")

    regions = []
    for i, r in enumerate(rough, start=1):
        cx = r["bbox"][0] + r["bbox"][2] / 2
        cy = r["bbox"][1] + r["bbox"][3] / 2
        win, _ = _window_around(gray, cx, cy, cfg["window_px"])
        pf = pitch_feat(win, cfg)
        features = dict(r["features"])
        pitch_px = pf["pitch_px"]
        if (pitch_px is None or pf["prom"] < cfg["prom_min"]
                or not (cfg["pitch_min_px"] <= pitch_px <= cfg["pitch_max_px"])):
            pitch_px = None
            features["log_pitch"] = None
        else:
            features["log_pitch"] = float(np.log(pitch_px))
        m = match_region(features, refs, cfg, same_cond)
        nearest = m["nearest"]
        rr = RoughnessRegion(
            rid=i, n_cells=r["n_cells"], bbox=r["bbox"],
            pitch_px=pitch_px,
            pitch_um=(pitch_px * cfg["mm_per_px"] * 1000.0) if pitch_px else None,
            direction_deg=pf["direction"] if pitch_px else None,
            prominence=pf["prom"],
            features=features,
            nearest_id=(nearest or {}).get("id", ""),
            nearest_ra=(nearest or {}).get("ra"),
            distance=m["distance"],
            distance2=m.get("distance2"),
            second_id=((m.get("second") or {}) or {}).get("id", ""),
            tier=m["tier"], note=m["note"], cells=r["cells"],
        )
        if pitch_px is None:
            rr.note = (rr.note + "；" if rr.note else "") + "无可靠间距"
        regions.append(rr)

    res = RoughnessResult(
        ok=bool(regions), note="" if regions else "没有找到可测的纹理区",
        regions=regions, n_cells=n_valid, n_valid=n_valid, n_fragments=n_frag,
        condition=condition or {}, same_cond=same_cond, warnings=warnings,
        mm_per_px=cfg["mm_per_px"], cell_px=int(cfg["cell_px"]), lines=[], src_desc=src_desc,
    )
    res.lines = format_report(res)
    res.debug_img = annotate(gray, res)
    return res


def format_report(res: RoughnessResult) -> list:
    lines = ["粗糙度样本比对（不是 Ra 值，只报「最像哪个参考」）"]
    cond = res.condition or {}
    bits = ["0.3x"]
    if cond.get("exposure_us"):
        bits.append(f"曝光 {cond['exposure_us']:.0f}us")
    if cond.get("mean") is not None:
        bits.append(f"均值 {cond['mean']:.0f}")
    bits.append("条件与库匹配" if res.same_cond else "条件与库不符（只用几何+尺度特征）")
    lines.append("条件：" + " / ".join(bits))
    lines.append(f"有效网格 {res.n_valid} 个，成区 {len(res.regions)} 个"
                 + (f"，碎片 {res.n_fragments} 个未列" if res.n_fragments else ""))
    if not res.regions:
        lines.append("没有找到可测的纹理区：可能太暗、无纹理或全过曝。")
    for r in res.regions:
        area = r.n_cells * (res.cell_px * res.mm_per_px) ** 2
        p = f"{r.pitch_um:.0f}µm" if r.pitch_um else "间距不可靠"
        dir_txt = f"方向 {r.direction_deg:.0f}°" if r.direction_deg is not None else "方向 —"
        d = f"d={r.distance:.1f}" if r.distance is not None else "d=—"
        d2 = f"，次近 {r.second_id} d={r.distance2:.1f}" if r.second_id and r.distance2 is not None else ""
        lines.append(
            f"R{r.rid}  {r.n_cells} 格（约 {area:.1f}mm²）  {p}  {dir_txt}  "
            f"最接近 {r.nearest_id}（{d}{d2}）→ {r.tier}"
            + (f"（{r.note}）" if r.note else "")
        )
    if res.warnings:
        lines.append("告警：" + "；".join(res.warnings))
    return lines


def annotate(gray: np.ndarray, res: RoughnessResult) -> np.ndarray:
    """分区标注图。图上文字只能 ASCII（cv2.putText 画不了中文）。"""
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    colors = [(0, 220, 0), (255, 170, 0), (0, 140, 255), (220, 0, 220), (255, 255, 0)]
    overlay = img.copy()
    for r in res.regions:
        color = colors[(r.rid - 1) % len(colors)]
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cs = res.cell_px
        for (ix, iy) in r.cells:
            mask[iy * cs:(iy + 1) * cs, ix * cs:(ix + 1) * cs] = 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, cnts, -1, color, -1)
    img = cv2.addWeighted(overlay, 0.28, img, 0.72, 0)
    for r in res.regions:
        color = colors[(r.rid - 1) % len(colors)]
        mask = np.zeros(gray.shape, dtype=np.uint8)
        for (ix, iy) in r.cells:
            cs = res.cell_px
            mask[iy * cs:(iy + 1) * cs, ix * cs:(ix + 1) * cs] = 255
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, color, 3)
        cs0 = res.cell_px
        cx = float(np.mean([c[0] for c in r.cells])) * cs0 + cs0 / 2
        cy = float(np.mean([c[1] for c in r.cells])) * cs0 + cs0 / 2
        p = f"{r.pitch_um:.0f}um" if r.pitch_um else "?um"
        d = f"d{r.distance:.1f}" if r.distance is not None else "d-"
        txt = f"R{r.rid} {p} ~{r.nearest_id} {d}"
        scale, thick = 0.7, 2
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        # 放在区域重心，且压到顶部横幅下面，避免被裁/压字
        bx = int(np.clip(cx - tw / 2, 8, max(img.shape[1] - tw - 8, 8)))
        by = int(np.clip(cy, 120, img.shape[0] - 12))
        cv2.rectangle(img, (bx - 4, by - th - 6), (bx + tw + 4, by + 6), (0, 0, 0), -1)
        cv2.putText(img, txt, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)
    banner = "ROUGHNESS MATCH (NOT Ra)"
    cv2.putText(img, banner, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, banner, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
    if not res.same_cond:
        warn = "CONDITION MISMATCH: geometry+scale only"
        cv2.putText(img, warn, (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(img, warn, (20, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2, cv2.LINE_AA)
    return img


def save_outputs(res: RoughnessResult) -> None:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    if res.debug_img is not None:
        ok, buf = cv2.imencode(".jpg", res.debug_img)
        if ok:
            buf.tofile(str(DEBUG_JPG))
            res.debug_jpg = DEBUG_JPG
    ts = res.timestamp.strftime("%Y%m%d_%H%M%S")
    txt = DEBUG_DIR / f"粗糙度报告_{ts}.txt"
    txt.write_text("\n".join(res.lines) + "\n", encoding="utf-8")
    res.report_txt = txt


def run_roughness_on_frame(frame: np.ndarray, args=None, exposure_us: Optional[float] = None,
                           cfg: Optional[dict] = None) -> RoughnessResult:
    """GUI/CLI 共用入口：读 config.ROUGHNESS，算完落盘。"""
    try:
        import config
        block = getattr(config, "ROUGHNESS", {}) or {}
    except Exception:
        block = {}
    cfg = _cfg(cfg)
    cfg.update(block)
    refs = load_refs(cfg["refs_path"])
    cond = {"lens": "0.3x", "exposure_us": exposure_us, "mean": float(np.mean(frame))}
    src = getattr(args, "image", None) or "camera"
    res = analyze(frame, refs, cfg, condition=cond, src_desc=str(src))
    save_outputs(res)
    return res


# ---------------- CLI ----------------

def main():
    ap = argparse.ArgumentParser(
        description="粗糙度样本比对（分区 + 最近邻；不报 Ra）。cwd 必须是 vision-roughness/")
    ap.add_argument("--image", help="分析一张已有照片")
    ap.add_argument("--rebuild-refs", action="store_true", help="用记录帧重建参考库 JSON")
    ap.add_argument("--refs", default=str(REF_PATH), help="参考库路径")
    args = ap.parse_args()

    if args.rebuild_refs:
        refs = build_refs(captures_dir="data/captures")
        p = save_refs(refs, args.refs)
        print(f"已写入 {p}：{len(refs['refs'])} 个参考")
        print("特征噪声:", {k: round(v, 4) for k, v in refs["noise"].items()})
        return

    if not args.image:
        raise SystemExit("要么 --image，要么 --rebuild-refs")
    gray = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise SystemExit(f"读不了图片：{args.image}（cwd 是否在 vision-roughness/？）")
    res = run_roughness_on_frame(gray, args)
    for ln in res.lines:
        print(ln)
    if res.report_txt:
        print(f"报告：{res.report_txt}")


if __name__ == "__main__":
    main()
