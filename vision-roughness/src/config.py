"""全局配置：换相机只需改这个文件，业务代码不用动。

换相机流程：
    1. 改下面的 CAMERA_TYPE / CAMERA_KWARGS；
    2. 用卡尺量出零件外径真值，重建 mm/px 换算系数：
           python src\\measure_ring.py --ref-mm <外径真值mm>
       系数跟着"相机+镜头+拍摄距离"走，三者任一变化都要重建。
"""

# ========== 相机配置 ==========
# 可选类型: "webcam"（USB/笔记本摄像头）| "hikvision"（海康工业相机）| "file"（调试用图片）
CAMERA_TYPE = "hikvision"
CAMERA_KWARGS = {
    # 留空(None) = 自动探测。优先级：这里的显式路径 > MVCAM_SDK_PATH/MVS_SDK_PATH
    # 环境变量 > MVS 默认安装位置 > 各固定盘 <盘>:\*\MVS\Development\Samples\Python\MvImport。
    # 现场装完 MVS（勾选 Python SDK）就不用改这行；装在非默认位置时再填绝对路径或设环境变量。
    "sdk_path": None,
    "exposure_us": 30000.0,      # 手动模式的固定曝光；自动标定只拿它当搜索起点
    "gain": 0,
    # 开机时按现场亮度自动标定曝光、标定完锁定（2026-10-07 加）。原因：固定 30ms
    # 在现场光不足时会把整帧打成全黑（实测均值 16/255），外圈检测全废——那比
    # "亮度漂移"严重得多。auto_target=110 取自唯一那张能稳定测出的标定图（实测
    # 均值 109.7）。要严格复现历史读数，把 auto_exposure 改成 False。
    "auto_exposure": True,
    "auto_target": 110.0,
    "auto_max_us": 200000.0,     # 曝光上限 200ms：再长实时取景就只剩几帧
    # 削顶像素（≥250）占比上限。亮金属过曝会把边缘往内推（实测孔壁比 0.630→0.618），
    # 超过这个比例就自动把曝光往下收；但不会收到把画面压暗（见 AUTO_MIN_MEAN）。
    "auto_sat_max": 0.01,
}

# 海康相机示例（MVS 装好后切换为下面几行）:
# CAMERA_TYPE = "hikvision"
# CAMERA_KWARGS = {"sdk_path": None, "exposure_us": 20000, "gain": 0,
#                  "auto_exposure": True, "auto_target": 110.0}


# ========== 侧视厚度（同一台相机换侧视远心镜头） ==========
# 流程：装侧视远心（0.3x/0.2x 以 10mm 量块标定为准）+ 背光 → --mode thickness 测厚度 → 换回顶视镜头 →
# 外径测量读这次缓存做高度补偿。相机是独占资源，不要试图同时开两个视角。
THICKNESS = {
    # 外径测量时厚度的来源：
    #   "latest" = 读 debug/thickness_latest.json（厚度模式刚测的那次，带时间戳）
    #   "manual" = 只认 --thickness / 界面输入
    "source": "latest",
    "max_age_min": 30,        # 缓存有效期：超过就拒绝补偿（宁可少补，不套错零件）

    # ---- 侧视几何（换镜头 / 换工装后按现场复核） ----
    "roi": None,              # (x0, x1) 列范围；None = 全宽
    # dark_part = 暗零件、亮背景 + 亮平台线（背光/白平台）；
    # bright_part = 亮零件（均匀亮的侧面）、暗背景 + 暗平台
    "polarity": "dark_part",
    "smooth_sigma": 1.5,
    "min_grad": 0.0,          # 0 = 按图自适应；背光很弱时可手填
    "min_profiles": 20,       # 至少这么多列同时找到上/下沿
    "min_valid_ratio": 0.5,   # 有效列至少占 ROI 的比例（零件占满 0.3x 视场时应接近全宽）
    "min_band_px": 80.0,      # band 最小高度（6.17µm/px 约 0.49mm）
    "max_band_px": 0.0,       # 0 = 按画面高度 0.95 倍；超过就认为零件出画/带子找错
    "min_step": 40.0,         # 上沿上方/下沿下方与带内的最小亮度差（灰阶）
    "warn_step": 100.0,       # 低于这个只告警（验收要求边缘对比 >100）
    "edge_search_px": 24,     # 首次越阈后找梯度峰值的窗口（离焦时峰值才无偏）
    "tilt_max_deg": 0.5,      # 上/下沿线允许的倾斜；超了告警
    "tilt_fail_deg": 2.0,     # 超过这个直接失败（1/cos 误差不可忽略）
    "max_mad_px": 5.0,        # 边/带高的离散度上限（MAD）
    # 标定后的倍率自检范围（仅告警，不阻断）：10mm 量块 0.3x≈1621px / 0.2x≈1081px
    "expected_mm_per_px": {"0.3x": (0.0060, 0.0063), "0.2x": (0.0090, 0.0095)},
}


# ========== 粗糙度样本比对（0.3x 顶视 + 环光） ==========
# 只回答「最像哪个参考样块 + 距离 + 是否超范围」，**不报 Ra 值**。
# 参考库是人可读的 JSON（models/roughness_refs.json）；判定阈值 t_same/t_diff
# 也放在那个 JSON 的 thresholds 里，避免两个真相源。
ROUGHNESS = {
    "cell_px": 256,          # 分区网格；0.3x 下约 1.6mm/格
    "min_cells": 3,          # 小于 3 格的区域当碎片，不列
    "hp_ks": 81,             # 去照明梯度的高通核
    "scales": (5, 15, 45, 85),
    "window_px": 512,        # 量刀纹间距的窗口
    "fft_pad": 1024,
    "mm_per_px": 0.00617,    # 0.3x 远心物方比例；与顶视 rig.json 不是同一个数（粗糙度专用，未单独标定）
    "refs_path": "models/roughness_refs.json",
}
