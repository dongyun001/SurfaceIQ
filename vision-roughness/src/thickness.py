r"""侧视厚度：量「零件上沿 → 零件下沿（平台线）」的像素差，再乘侧视 mm/px。

为什么单独一个文件：
    `measure_ring.py` 是业务入口（同心边 + 孔 + 报告），`fit_ellipse_ring.py` 是椭圆
    几何内核。侧视厚度是**一维水平边**的另一件事（逐列找上/下两条边 + 中位），
    塞进任何一边都会把职责搅在一起。

它只回答一个问题：**这条侧影的上沿到下沿差多少毫米**。不猜、不补：
看不到上/下沿就报失败；mm/px 没标定时只给像素，不给毫米。

物理前提（写进报告，别让读数看起来像"厚度真值"）：
    - 零件坐在平台上；上沿 = 整体最高顶面，下沿 = 零件/平台线（中间台阶/倒角不算）；
    - 相机纯侧视、水平；上沿上方是背景（暗零件→亮背景；亮零件→暗背景），
      下沿下方是平台线（建议白色哑光平台/白纸，亮零件则用暗平台）；
    - 零件可以占满视场（0.3x 视场只有 24.8×18.7mm，0.2x 为 37.2×28.1mm），不需要旁边台面线；
    - 外缘倒角/台阶会让读数略偏，可用同族零件卡尺真值给 offset_mm。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

DEBUG_DIR = Path("debug")
DEBUG_JPG = DEBUG_DIR / "thickness_debug.jpg"
CACHE_PATH = DEBUG_DIR / "thickness_latest.json"

# 侧视几何默认值；现场参数在 src/config.py 的 THICKNESS 里覆盖。
DEFAULT_CFG = {
    "roi": None,             # (x0, x1) 列范围；None = 全宽
    # dark_part = 暗零件、亮背景 + 亮平台线；bright_part = 亮零件、暗背景 + 暗平台
    "polarity": "dark_part",
    "smooth_sigma": 1.5,
    "min_grad": 0.0,         # 0 = 按图自适应
    "min_profiles": 20,      # 至少这么多列同时找到上/下沿
    "min_valid_ratio": 0.5,  # 有效列至少占 ROI 的比例（零件占满视场时应接近全宽）
    "min_band_px": 80.0,     # band 最小高度（6.17µm/px 约 0.49mm）
    "max_band_px": 0.0,      # 0 = 按画面高度 0.95 倍；超过就认为零件出画/带子找错
    "min_step": 40.0,        # 上沿上方/下沿下方与带内的最小亮度差（灰阶）
    "warn_step": 100.0,      # 低于这个只告警（验收要求边缘对比 >100）
    "edge_search_px": 24,    # 首次越阈后，往后找梯度峰值的窗口（离焦时峰值才无偏）
    "tilt_max_deg": 0.5,     # 上/下沿线允许的倾斜
    "tilt_fail_deg": 2.0,    # 超过这个直接失败（1/cos 误差不可忽略）
    "max_mad_px": 5.0,       # 边/带高的离散度上限（MAD）
}


@dataclass
class ThicknessResult:
    """一次厚度测量的全部结果（CLI 打印它，GUI 显示它，绝不各自再算一遍）。"""

    ok: bool                       # 结构上量到了上沿和下沿（不代表 mm 已标定）
    note: str = ""                 # 失败原因 / 告警
    mm: Optional[float] = None     # 没标定 mm/px 时为 None
    px: Optional[float] = None     # band 高度（下沿 − 上沿）
    top_y: Optional[float] = None
    bottom_y: Optional[float] = None
    top_tilt_deg: float = 0.0
    bottom_tilt_deg: float = 0.0
    top_mad_px: float = 0.0
    bottom_mad_px: float = 0.0
    band_mad_px: float = 0.0
    top_grad: float = 0.0          # 上沿梯度峰值（平滑后，灰阶/px）
    bottom_grad: float = 0.0
    top_step: float = 0.0          # 上沿跨边亮度差（灰阶）
    bottom_step: float = 0.0
    n_columns: int = 0             # ROI 总列数
    n_valid: int = 0               # 同时找到上/下沿的列数
    mm_per_px: Optional[float] = None
    offset_mm: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    src_desc: str = ""
    lines: list = field(default_factory=list)
    debug_img: Optional[np.ndarray] = None
    debug_jpg: Optional[Path] = None
    report_txt: Optional[Path] = None
    # 连拍（--repeat N）：同一相机会话、曝光锁定后 N 帧取中位，这里记录帧数与极差
    frames: int = 1
    frames_ok: int = 0
    px_min: Optional[float] = None
    px_max: Optional[float] = None
    mm_min: Optional[float] = None
    mm_max: Optional[float] = None


# ---------------- 几何 ----------------

def _subpixel(col: np.ndarray, yy: int) -> float:
    if yy <= 0 or yy >= len(col) - 1:
        return float(yy)
    a, b, c = float(col[yy - 1]), float(col[yy]), float(col[yy + 1])
    den = a - 2 * b + c
    dy = 0.5 * (a - c) / den if abs(den) > 1e-6 else 0.0
    return float(yy) + (dy if abs(dy) <= 1.0 else 0.0)


def _band_columns(gray: np.ndarray, cfg: dict):
    """逐列找零件的上沿和下沿（同列 band），返回 (cols, rej, blur)。

    polarity=dark_part：零件侧面比背景/平台暗。
      上沿 = 从上往下第一条强边（背景→零件，-d 的正峰）；
      下沿 = 上沿之后最后一条强边（零件→平台/背景，+d 的正峰）。
    polarity=bright_part：零件侧面比背景/平台亮，符号反过来。
    上下沿都要求贴着的区域是背景极性（上沿上方、下沿下方），否则是内部台阶/顶面出画/下沿没露出。
    """
    g = gray.astype(np.float32)
    sigma = float(cfg.get("smooth_sigma") or 0.0)
    blur = cv2.GaussianBlur(g, (0, 0), sigma) if sigma > 0 else g

    d = np.empty_like(blur)
    d[:-1] = blur[1:] - blur[:-1]
    d[-1] = 0.0
    dark = cfg.get("polarity", "dark_part") == "dark_part"
    up = -d if dark else d           # 上沿方向（背景 -> 零件）
    down = -up                       # 下沿方向（零件 -> 平台/背景）

    min_grad = float(cfg.get("min_grad") or 0.0)
    if min_grad <= 0:
        # 用整幅的 99.5 分位当"强边"参考：两条边占的像素远少于 0.5% 以外的主体，
        # 所以这个分位落在边的梯度尾部，再乘 0.15 能照顾到离焦的缓坡。
        min_grad = max(2.0, 0.15 * float(np.percentile(np.abs(d), 99.5)))

    min_band = float(cfg.get("min_band_px", 80.0))
    max_band_cfg = float(cfg.get("max_band_px") or 0.0)
    min_step = float(cfg.get("min_step", 20.0))
    win = max(4, int(cfg.get("edge_search_px") or 24))

    h, w = blur.shape
    max_band = max_band_cfg if max_band_cfg > 0 else 0.95 * h
    x0, x1 = cfg.get("roi") or (0, w)
    x0, x1 = max(0, int(x0)), min(w, int(x1))

    cols = {k: [] for k in ("x", "top", "bot", "band", "gt", "gb", "st", "sb")}
    rej = {"no_top": 0, "no_bottom": 0, "top_bg": 0, "bot_bg": 0, "band": 0, "edge": 0}

    for x in range(x0, x1):
        cu = up[:, x]
        cd = down[:, x]

        # ---- 上沿：从上往下第一条强边 ----
        idx = np.flatnonzero(cu >= min_grad)
        if idx.size == 0:
            rej["no_top"] += 1
            continue
        y0 = int(idx[0])
        if y0 < 4 or y0 >= h - 4:
            rej["edge"] += 1
            continue
        hi = min(h - 2, y0 + win)
        if hi <= y0:
            rej["edge"] += 1
            continue
        yy = y0 + int(np.argmax(cu[y0:hi]))
        yt = _subpixel(cu, yy)
        if yt < 4 or yt > h - 4:
            rej["edge"] += 1
            continue

        # 上沿上方必须是背景极性；否则是内部台阶，或者整体顶面出画了
        a0, a1 = max(0, int(yt) - 30), max(1, int(yt) - 6)
        above = float(np.median(blur[a0:a1, x]))
        i0, i1 = int(yt) + 8, min(h, int(yt) + 40)
        inside_t = float(np.median(blur[i0:i1, x])) if i1 > i0 else float(blur[min(h - 1, int(yt) + 2), x])
        step_t = (above - inside_t) if dark else (inside_t - above)
        if step_t < min_step:
            rej["top_bg"] += 1
            continue

        # ---- 下沿：上沿之后最后一条强边（与上沿极性相反）----
        start = int(yt) + 3
        if start >= h - 4:
            rej["no_bottom"] += 1
            continue
        idx2 = np.flatnonzero(cd[start:] >= min_grad)
        if idx2.size == 0:
            rej["no_bottom"] += 1
            continue
        ylast = start + int(idx2[-1])
        lo2 = max(start, ylast - win)
        hi2 = min(h - 1, ylast + 2)
        if hi2 <= lo2:
            rej["no_bottom"] += 1
            continue
        yy2 = lo2 + int(np.argmax(cd[lo2:hi2]))
        yb = _subpixel(cd, yy2)
        if yb > h - 4:
            rej["edge"] += 1
            continue

        band = yb - yt
        if band < min_band or band > max_band:
            rej["band"] += 1
            continue

        # 下沿下方必须是背景/平台极性；否则可能是内部高光/反射
        b0, b1 = int(yb) + 2, min(h, int(yb) + 16)
        below = float(np.percentile(blur[b0:b1, x], 80)) if b1 > b0 else float(blur[min(h - 1, int(yb) + 2), x])
        ib0, ib1 = max(0, int(yb) - 40), max(1, int(yb) - 8)
        inside_b = float(np.median(blur[ib0:ib1, x])) if ib1 > ib0 else float(blur[max(0, int(yb) - 2), x])
        step_b = (below - inside_b) if dark else (inside_b - below)
        if step_b < min_step:
            rej["bot_bg"] += 1
            continue

        cols["x"].append(float(x))
        cols["top"].append(yt)
        cols["bot"].append(yb)
        cols["band"].append(band)
        cols["gt"].append(float(cu[yy]))
        cols["gb"].append(float(cd[yy2]))
        cols["st"].append(abs(step_t))
        cols["sb"].append(abs(step_b))

    return {k: np.asarray(v, float) for k, v in cols.items()}, rej, blur


def _mad(v: np.ndarray) -> float:
    m = float(np.median(v))
    return float(np.median(np.abs(v - m)) * 1.4826)


def _tilt_deg(xs: np.ndarray, ys: np.ndarray) -> float:
    if xs.size < 3 or float(np.ptp(xs)) < 1.0:
        return 0.0
    slope, _ = np.polyfit(xs, ys, 1)
    return float(np.degrees(np.arctan(slope)))


def _rej_detail(rej: dict, cfg: dict) -> str:
    parts = []
    if rej.get("top_bg"):
        parts.append(f"{rej['top_bg']} 列上沿上方不是背景（顶面出画/被台阶或遮挡挡住）")
    if rej.get("bot_bg"):
        parts.append(f"{rej['bot_bg']} 列下沿下方不是平台/背景（下沿没露出或极性不对）")
    if rej.get("no_top"):
        parts.append(f"{rej['no_top']} 列找不到上沿")
    if rej.get("no_bottom"):
        parts.append(f"{rej['no_bottom']} 列找不到下沿")
    if rej.get("band"):
        parts.append(f"{rej['band']} 列 band 高度不在 {float(cfg['min_band_px']):.0f}px 以上/画面内")
    if rej.get("edge"):
        parts.append(f"{rej['edge']} 列贴画面边缘（零件出画）")
    return "；".join(parts)


def _fail_note(rej: dict, n_valid: int, n_columns: int, cfg: dict) -> str:
    detail = _rej_detail(rej, cfg)
    return f"有效 {n_valid}/{n_columns} 列" + ("；" + detail if detail else "")


def measure_thickness(gray: np.ndarray, cfg: Optional[dict] = None,
                      mm_per_px: Optional[float] = None, offset_mm: float = 0.0,
                      src_desc: str = "") -> ThicknessResult:
    """量一次厚度。`ok=True` 只表示结构上找到了上/下沿；`mm` 需要 mm_per_px。"""
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    res = ThicknessResult(ok=False, mm_per_px=mm_per_px, offset_mm=float(offset_mm),
                          src_desc=src_desc)

    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    cols, rej, _blur = _band_columns(gray, cfg)
    x0, x1 = cfg.get("roi") or (0, w)
    res.n_columns = max(1, int(min(w, int(x1)) - max(0, int(x0))))
    res.n_valid = int(cols["x"].size)

    if cols["x"].size < int(cfg["min_profiles"]):
        res.note = _fail_note(rej, res.n_valid, res.n_columns, cfg)
        res.debug_img = _draw_debug(gray, cols, res, cfg)
        res.lines = format_report(res)
        return res

    res.top_y = float(np.median(cols["top"]))
    res.bottom_y = float(np.median(cols["bot"]))
    res.px = float(np.median(cols["band"]))
    res.top_mad_px = _mad(cols["top"])
    res.bottom_mad_px = _mad(cols["bot"])
    res.band_mad_px = _mad(cols["band"])
    res.top_tilt_deg = _tilt_deg(cols["x"], cols["top"])
    res.bottom_tilt_deg = _tilt_deg(cols["x"], cols["bot"])
    res.top_grad = float(np.median(cols["gt"]))
    res.bottom_grad = float(np.median(cols["gb"]))
    res.top_step = float(np.median(cols["st"]))
    res.bottom_step = float(np.median(cols["sb"]))

    min_valid = max(int(cfg["min_profiles"]),
                    int(round(float(cfg.get("min_valid_ratio", 0.5)) * res.n_columns)))
    if res.n_valid < min_valid:
        detail = _rej_detail(rej, cfg)
        res.note = (f"有效列 {res.n_valid}/{res.n_columns} < 要求 {min_valid} 列"
                    + ("：" + detail if detail else "")
                    + "；零件没占满 ROI，或上/下沿对比不足/被台阶反光挡住")
        res.debug_img = _draw_debug(gray, cols, res, cfg)
        res.lines = format_report(res)
        return res

    if res.px <= 0:
        res.note = "band 高度 <= 0：检查画面方向与极性"
        res.debug_img = _draw_debug(gray, cols, res, cfg)
        res.lines = format_report(res)
        return res

    tfail = float(cfg.get("tilt_fail_deg", 2.0))
    if max(abs(res.top_tilt_deg), abs(res.bottom_tilt_deg)) > tfail:
        res.note = (f"水平线倾斜（上沿 {res.top_tilt_deg:+.2f}°、下沿 {res.bottom_tilt_deg:+.2f}°）"
                    f" > {tfail:.1f}°：先调水平（相机滚转）再测，否则厚度按 1/cos 偏")
        res.debug_img = _draw_debug(gray, cols, res, cfg)
        res.lines = format_report(res)
        return res

    res.ok = True
    if mm_per_px:
        res.mm = res.px * float(mm_per_px) + float(offset_mm)
    # 没标定时不写 note：报告已用 mm_per_px is None 明确写「只给像素」，
    # 免得标定成功后同一句话还留在报告里。

    warns = []
    if max(res.top_mad_px, res.bottom_mad_px, res.band_mad_px) > float(cfg["max_mad_px"]):
        warns.append(f"边的离散度偏大（MAD top {res.top_mad_px:.1f} / bot {res.bottom_mad_px:.1f} "
                     f"/ band {res.band_mad_px:.1f}px）：相机/零件可能倾斜，或对焦/背光不均")
    tmax = float(cfg["tilt_max_deg"])
    if max(abs(res.top_tilt_deg), abs(res.bottom_tilt_deg)) > tmax:
        warns.append(f"水平线倾斜（上沿 {res.top_tilt_deg:+.2f}°、下沿 {res.bottom_tilt_deg:+.2f}°）"
                     "：把相机调水平（滚转）")
    if abs(res.top_tilt_deg - res.bottom_tilt_deg) > tmax:
        warns.append("上沿与下沿不平行：零件可能没放平，或上/下沿取到了不同台阶")
    wstep = float(cfg.get("warn_step", 100.0))
    if min(res.top_step, res.bottom_step) < wstep:
        warns.append(f"边缘对比偏低（step 上沿 {res.top_step:.0f} / 下沿 {res.bottom_step:.0f} "
                     f"< {wstep:.0f}）：验收要求 >100；加强背景/平台对比（背光/白平台/匀光）")
    if warns:
        res.note = "；".join(warns)

    res.debug_img = _draw_debug(gray, cols, res, cfg)
    res.lines = format_report(res)
    return res


# ---------------- 连拍聚合 ----------------

def aggregate(results: list) -> ThicknessResult:
    """把同一会话连拍的多帧结果合成一次读数（中位 + 极差，不改单帧判定）。

    有效帧必须过半（至少 ceil(N/2)）：只有一两帧凑巧成立时不给读数，
    否则会把偶发成功当成稳定测量。失败时保留有效列最多的那帧做诊断。
    """
    if not results:
        raise ValueError("aggregate 需要至少一帧结果")
    n = len(results)
    if n == 1:
        r = results[0]
        r.frames, r.frames_ok = 1, (1 if r.ok else 0)
        return r

    ok = [r for r in results if r.ok and r.px is not None]
    need = max(1, (n + 1) // 2)
    if len(ok) < need:
        best = max(results, key=lambda r: (int(r.ok), r.n_valid, r.px or 0.0))
        best.frames, best.frames_ok = n, len(ok)
        if ok:
            best.px_min = min(r.px for r in ok)
            best.px_max = max(r.px for r in ok)
        extra = f"连拍 {n} 帧只有 {len(ok)} 帧有效（要求 ≥{need} 帧）"
        best.note = (best.note + "；" + extra) if best.note else extra
        if best.ok:
            best.ok = False
        best.lines = format_report(best)
        return best

    def _med(vals):
        return float(np.median([v for v in vals if v is not None]))

    med_px = _med([r.px for r in ok])
    base = min(ok, key=lambda r: abs(float(r.px) - med_px))
    base.top_y = _med([r.top_y for r in ok])
    base.bottom_y = _med([r.bottom_y for r in ok])
    base.px = med_px
    base.top_mad_px = _med([r.top_mad_px for r in ok])
    base.bottom_mad_px = _med([r.bottom_mad_px for r in ok])
    base.band_mad_px = _med([r.band_mad_px for r in ok])
    base.top_tilt_deg = _med([r.top_tilt_deg for r in ok])
    base.bottom_tilt_deg = _med([r.bottom_tilt_deg for r in ok])
    base.top_grad = _med([r.top_grad for r in ok])
    base.bottom_grad = _med([r.bottom_grad for r in ok])
    base.top_step = _med([r.top_step for r in ok])
    base.bottom_step = _med([r.bottom_step for r in ok])
    base.n_valid = int(round(_med([r.n_valid for r in ok])))
    base.n_columns = int(round(_med([r.n_columns for r in ok])))
    base.frames, base.frames_ok = n, len(ok)
    base.px_min, base.px_max = min(r.px for r in ok), max(r.px for r in ok)
    mms = [r.mm for r in ok if r.mm is not None]
    if len(mms) == len(ok) and mms:
        base.mm = _med(mms)
        base.mm_min, base.mm_max = min(mms), max(mms)
    else:
        base.mm = None
        base.mm_min = base.mm_max = None
    base.timestamp = max(r.timestamp for r in ok)
    base.lines = format_report(base)
    return base


# ---------------- 输出 ----------------

def format_report(res: ThicknessResult) -> list:
    """文字报告（与 CLI 打印、GUI 提醒共用同一份）。"""
    L = ["\n===== 厚度测量（侧视）====="]
    L.append(f"时间: {res.timestamp.strftime('%Y-%m-%d %H:%M:%S')}    图像: {res.src_desc}")
    if res.mm_per_px is not None:
        L.append(f"侧视标定: {res.mm_per_px:.6f} mm/px"
                 + (f"，偏置 {res.offset_mm:+.3f} mm" if res.offset_mm else ""))
    else:
        L.append("侧视标定: 无（本次只给像素；用 --side-ref-mm 标定后才有毫米）")

    if not res.ok:
        L.append(f"测量失败: {res.note}")
        if res.top_y is not None:
            L.append(f"诊断（不作读数）: 上沿 y={res.top_y:.1f}  下沿 y={res.bottom_y:.1f}px，"
                     f"band {res.px:.1f}px，有效列 {res.n_valid}/{res.n_columns}，"
                     f"step {res.top_step:.0f}/{res.bottom_step:.0f}")
        if res.frames > 1:
            L.append(f"连拍: {res.frames} 帧，有效 {res.frames_ok} 帧")
        L.append("提示: 侧视要看清零件的上沿和下沿——上沿上方是背景（暗零件→亮背景/背光；"
                 "亮零件→暗背景），下沿下方是平台线（暗零件→亮平台/白纸；亮零件→暗平台）。"
                 "零件占满视场也可以，只要上/下沿都在画面里；中间台阶/倒角不算，"
                 "厚度取最高顶面到平台线。")
        return L

    L.append(f"零件上沿: y={res.top_y:9.1f}px（MAD {res.top_mad_px:.1f}px，"
             f"倾斜 {res.top_tilt_deg:+.2f}°）")
    L.append(f"零件下沿: y={res.bottom_y:9.1f}px（MAD {res.bottom_mad_px:.1f}px，"
             f"倾斜 {res.bottom_tilt_deg:+.2f}°）")
    if res.mm is not None:
        L.append(f"厚度: {res.mm:8.3f} mm   （{res.px:.1f}px × {res.mm_per_px:.6f}"
                 + (f" + {res.offset_mm:+.3f}" if res.offset_mm else "") + "）")
    else:
        L.append(f"厚度: 未标定   （band {res.px:.1f}px）")
    L.append(f"边缘: 上沿 step {res.top_step:.0f} / grad {res.top_grad:.1f}；"
             f"下沿 step {res.bottom_step:.0f} / grad {res.bottom_grad:.1f}")
    L.append(f"一致性: 有效列 {res.n_valid}/{res.n_columns}，band MAD {res.band_mad_px:.1f}px，"
             f"两线斜率差 {abs(res.top_tilt_deg - res.bottom_tilt_deg):+.2f}°")
    if res.frames > 1:
        if res.px is not None and res.px_min is not None:
            line = (f"连拍: {res.frames} 帧，有效 {res.frames_ok} 帧；px 中位 {res.px:.1f}"
                    f"（{res.px_min:.1f}~{res.px_max:.1f}，极差 {res.px_max - res.px_min:.1f}px）")
            if res.mm is not None and res.mm_min is not None:
                line += (f"；mm 中位 {res.mm:.3f}"
                         f"（{res.mm_min:.3f}~{res.mm_max:.3f}，极差 {res.mm_max - res.mm_min:.3f}mm）")
            L.append(line)
        else:
            L.append(f"连拍: {res.frames} 帧，有效 {res.frames_ok} 帧")
    if res.note:
        L.append(f"⚠️  {res.note}")
    L.append("前提: 零件坐在平台上；上沿=整体最高顶面，下沿=零件/平台线；中间台阶/倒角不算"
             "（可用同族零件卡尺真值给 offset_mm）")
    return L


def _draw_debug(gray: np.ndarray, cols: dict, res: ThicknessResult, cfg: dict) -> np.ndarray:
    """调试图：标出上/下沿。文字只能用 ASCII（cv2.putText 画不了中文）。"""
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR) if gray.ndim == 2 else gray.copy()
    h, w = img.shape[:2]
    x0, x1 = cfg.get("roi") or (0, w)
    cv2.rectangle(img, (int(x0), 1), (int(x1) - 1, h - 2), (0, 200, 255), 2)

    xs = cols.get("x", np.asarray([]))
    if res.top_y is not None and xs.size:
        for x, y in zip(xs, cols["top"]):
            cv2.circle(img, (int(x), int(round(y))), 1, (0, 255, 0), -1)
        for x, y in zip(xs, cols["bot"]):
            cv2.circle(img, (int(x), int(round(y))), 1, (255, 160, 0), -1)
        yt, yb = int(round(res.top_y)), int(round(res.bottom_y))
        cv2.line(img, (int(x0), yt), (int(x1) - 1, yt), (0, 255, 0), 2)
        cv2.line(img, (int(x0), yb), (int(x1) - 1, yb), (255, 160, 0), 2)
        if res.mm is not None:
            txt = f"t={res.mm:.3f}mm  px={res.px:.1f}"
        else:
            txt = f"px={res.px:.1f} (uncalibrated)"
        cv2.putText(img, txt, (int(x0) + 8, max(28, yt - 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img, f"top {res.top_tilt_deg:+.2f}deg  bot {res.bottom_tilt_deg:+.2f}deg",
                    (int(x0) + 8, min(h - 12, yb + 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 160, 0), 2, cv2.LINE_AA)
    else:
        cv2.putText(img, "no valid band", (int(x0) + 8, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
    return img


def save_outputs(res: ThicknessResult) -> None:
    """落盘调试图 + 文字报告。路径含中文时 imwrite 会静默失败，所以用 imencode。"""
    DEBUG_DIR.mkdir(exist_ok=True)
    if res.debug_img is not None:
        ok, buf = cv2.imencode(".jpg", res.debug_img)
        if ok:
            buf.tofile(str(DEBUG_JPG))
            res.debug_jpg = DEBUG_JPG
    rep = DEBUG_DIR / f"厚度报告_{res.timestamp.strftime('%Y%m%d_%H%M%S')}.txt"
    try:
        rep.write_text("\n".join(res.lines), encoding="utf-8")
        res.report_txt = rep
    except OSError:
        res.report_txt = None


def side_mm_per_px(res: ThicknessResult, ref_mm: float) -> float:
    """标定：mm/px = 量块真值 / 实测 band 像素差。只许用量块/卡尺真值，不许用标称直径。"""
    if not res.px or res.px <= 0:
        raise ValueError("没有量出上沿-下沿的 band 像素差，不能标定")
    return float(ref_mm) / float(res.px)


# ---------------- 厚度缓存（给外径测量用） ----------------

def write_cache(res: ThicknessResult, source: str = "side_camera") -> None:
    """把刚测的厚度写进 debug/thickness_latest.json（带时间戳，供外径测量读取）。"""
    if res.mm is None:
        return
    DEBUG_DIR.mkdir(exist_ok=True)
    data = {
        "mm": round(float(res.mm), 4),
        "px": round(float(res.px or 0.0), 2),
        "at": res.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "mm_per_px": res.mm_per_px,
        "offset_mm": res.offset_mm,
    }
    try:
        CACHE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    except OSError:
        pass


def read_cache(max_age_min: float = 30.0):
    """读厚度缓存，返回 (mm 或 None, 测量时间字符串, 说明)。过期/损坏都拒绝。"""
    try:
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "", "没有厚度缓存（先跑 --mode thickness 测一次）"
    try:
        at = datetime.strptime(str(data["at"]), "%Y-%m-%d %H:%M:%S")
        age = (datetime.now() - at).total_seconds() / 60.0
        mm = float(data["mm"])
    except (KeyError, TypeError, ValueError):
        return None, "", "厚度缓存格式不对（删掉 debug/thickness_latest.json 重测）"
    if age > max_age_min:
        return None, str(data.get("at", "")), (f"厚度缓存已过期（{age:.0f} 分钟前，"
                                               f"上限 {max_age_min:.0f} 分钟）")
    return mm, str(data.get("at", "")), ""


# ---------------- 合成图自检（不接相机，部署/回归前用） ----------------

def _synth_band_image(h: int = 1200, w: int = 1600, top=300, bot=900,
                      polarity: str = "dark_part", step: float = 120.0,
                      internal=None, below_same: bool = False,
                      noise: float = 0.8, sigma: float = 3.0) -> np.ndarray:
    """合成侧视「亮–暗–亮 / 暗–亮–暗」band 图（带 σ 模糊与轻微噪声，模拟离焦）。"""
    dark = polarity == "dark_part"
    bg = 200.0 if dark else 55.0
    fg = bg - step if dark else bg + step
    top_a = np.broadcast_to(np.asarray(top, np.float32), (w,))
    bot_a = np.broadcast_to(np.asarray(bot, np.float32), (w,))
    yy = np.arange(h, dtype=np.float32)[:, None]
    mask = (yy >= top_a[None, :]) & (yy < bot_a[None, :])
    img = np.where(mask, fg, bg).astype(np.float32)
    if below_same:
        img[yy >= bot_a[None, :]] = fg
    if internal is not None:
        y0, y1, delta = internal
        img[y0:y1, :] += float(delta)
    img = cv2.GaussianBlur(img, (0, 0), sigma)
    rng = np.random.default_rng(0)
    img += rng.normal(0.0, noise, img.shape)
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def synthetic_self_test() -> list:
    """合成图自检，返回 [(名称, 是否通过, 说明)]；不碰相机、不写档案。"""
    out = []

    def add(name, ok, detail=""):
        out.append((name, bool(ok), detail))

    base = {**DEFAULT_CFG, "mm_per_px": None}
    for pol in ("dark_part", "bright_part"):
        img = _synth_band_image(polarity=pol)
        r = measure_thickness(img, {**base, "polarity": pol}, mm_per_px=0.01)
        good = (r.ok and r.px is not None and abs(r.px - 600.0) <= 1.0
                and r.mm is not None and abs(r.mm - 6.0) <= 0.02)
        add(f"{pol} 合成带 600px→6.000mm", good,
            f"ok={r.ok} px={r.px} mm={r.mm} note={r.note}")

    img = _synth_band_image(internal=(500, 650, 90.0))
    r = measure_thickness(img, base, mm_per_px=0.01)
    add("带内亮台阶不打断 band", r.ok and r.px is not None and abs(r.px - 600.0) <= 1.0,
        f"ok={r.ok} px={r.px} mm={r.mm}")

    r = measure_thickness(_synth_band_image(top=0, bot=900), base, mm_per_px=0.01)
    add("顶面出画必须失败", not r.ok, f"note={r.note}")

    r = measure_thickness(_synth_band_image(below_same=True), base, mm_per_px=0.01)
    add("下沿无对比必须失败", not r.ok, f"note={r.note}")

    r = measure_thickness(_synth_band_image(step=30.0), base, mm_per_px=0.01)
    add("低对比（step<40）必须失败", not r.ok, f"note={r.note}")

    r = measure_thickness(_synth_band_image(bot=360), base, mm_per_px=0.01)
    add("细带（<80px）必须失败", not r.ok, f"note={r.note}")

    xs = np.arange(1600, dtype=np.float32)
    tilt_top = 400.0 + xs * np.tan(np.radians(3.0))
    img = _synth_band_image(top=tilt_top, bot=900)
    r = measure_thickness(img, base, mm_per_px=0.01)
    add("倾斜 >2° 必须失败", (not r.ok) and ("倾斜" in (r.note or "")),
        f"note={r.note}")
    return out
