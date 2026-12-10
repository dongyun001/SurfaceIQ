r"""粗糙度样本比对 GUI（独立窗口，0.3x 顶视）。

一键：抓一帧 → 把视野分成若干纹理区 → 每个区报「最接近哪个参考样块 + 距离 + 档位」。

**这不是 Ra 值。** 界面上会一直写着这句话，避免被当成粗糙度计。

用法：
    粗糙度.bat                         # 相机实时取景
    python src\gui_roughness.py --image data\captures\xxx.jpg

相机是独占资源：**不要和 gui_ring.py 同时开**（会撞 0x80000203）。
"""
import argparse
import base64
import os
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from queue import Empty, Queue
from tkinter import filedialog

import cv2
import tkinter.font as tkfont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config                      # noqa: E402
import roughness                   # noqa: E402
from camera_adapter import create_camera   # noqa: E402

VIEW_W, VIEW_H = 900, 679
COLOR_BG = "#f5f6f8"
COLOR_CARD = "#ffffff"
COLOR_TEXT = "#1f2937"
COLOR_MUTED = "#6b7280"
COLOR_WARN = "#b45309"
COLOR_BAD = "#b91c1c"
COLOR_OK = "#047857"
COLOR_BUSY = "#1d4ed8"
COLOR_CANVAS = "#111318"


def _ui_font(root, size=10, bold=False):
    families = set(tkfont.families(root))
    for name in ("Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI"):
        if name in families:
            return (name, size, "bold") if bold else (name, size)
    return ("TkDefaultFont", size, "bold") if bold else ("TkDefaultFont", size)


def _encode(img, width):
    """BGR/gray → 缩到 width 的 PNG 字节。"""
    if img is None:
        return None
    h, w = img.shape[:2]
    if w != width:
        img = cv2.resize(img, (width, max(int(h * width / w), 1)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else None


class RoughSource(threading.Thread):
    """单线程取图 + 测一次粗糙度。相机独占：所有 capture 都在这个线程里。"""

    def __init__(self, args, view_w=VIEW_W):
        super().__init__(daemon=True)
        self.args = args
        self.view_w = view_w
        self.preview_q = Queue(maxsize=2)
        self.event_q = Queue()
        self.req = threading.Event()
        self.paused = threading.Event()
        self.stop_event = threading.Event()
        self.cam = None
        self.exposure_us = None

    def request(self):
        self.req.set()

    def _put_preview(self, buf):
        if buf is None:
            return
        try:
            self.preview_q.put_nowait(buf)
        except Exception:
            try:
                self.preview_q.get_nowait()
                self.preview_q.put_nowait(buf)
            except Exception:
                pass

    def run(self):
        try:
            self.cam = create_camera(config.CAMERA_TYPE, **config.CAMERA_KWARGS)
        except Exception as e:                       # 相机被占用/没插
            self.event_q.put(("error", e))
            return
        self.exposure_us = getattr(self.cam, "exposure_us", None)
        self.event_q.put(("opened", self.exposure_us))
        try:
            with self.cam:
                while not self.stop_event.is_set():
                    if self.paused.is_set() and not self.req.is_set():
                        time.sleep(0.05)
                        continue
                    frame = self.cam.capture()
                    if frame is None:
                        time.sleep(0.05)
                        continue
                    if self.req.is_set():
                        self.req.clear()
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
                        try:
                            res = roughness.run_roughness_on_frame(
                                gray, self.args, exposure_us=self.exposure_us)
                            thumb = _encode(res.debug_img, self.view_w) if res.debug_img is not None else None
                            self.event_q.put(("roughness", (res, thumb)))
                        except Exception as e:
                            self.event_q.put(("error", e))
                        continue
                    if not self.paused.is_set():
                        self._put_preview(_encode(frame, self.view_w))
                    time.sleep(0.03)
        except Exception as e:
            self.event_q.put(("error", e))
        finally:
            try:
                self.cam.close()
            except Exception:
                pass


class RoughWindow:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.src = None
        self.frozen = False
        self.full_img = None
        self._photo = None
        self.ui = _ui_font(root)

        root.title("粗糙度样本比对 - SurfaceIQ（不是 Ra 值）")
        root.configure(bg=COLOR_BG)
        root.geometry("1320x760")
        root.minsize(1080, 640)

        left = tk.Frame(root, bg=COLOR_BG, width=380)
        left.pack(side="left", fill="y", padx=(10, 6), pady=10)
        left.pack_propagate(False)
        right = tk.Frame(root, bg=COLOR_BG)
        right.pack(side="left", fill="both", expand=True, padx=(0, 10), pady=10)

        tk.Label(left, text="粗糙度样本比对", font=_ui_font(root, 15, True),
                 bg=COLOR_BG, fg=COLOR_TEXT).pack(anchor="w")
        tk.Label(left, text="不是 Ra 值：只报「最像哪个参考块 + 距离 + 档位」",
                 font=_ui_font(root, 9), bg=COLOR_BG, fg=COLOR_BAD,
                 wraplength=350, justify="left").pack(anchor="w", pady=(2, 8))

        btns = tk.Frame(left, bg=COLOR_BG)
        btns.pack(fill="x", pady=(0, 8))
        self.btn_measure = self._button(btns, "测粗糙度", self.do_measure, primary=True)
        self.btn_measure.pack(side="left", padx=(0, 6))
        self.btn_pause = self._button(btns, "暂停预览", self.toggle_pause)
        self.btn_pause.pack(side="left", padx=(0, 6))
        self._button(btns, "打开图片", self.open_image).pack(side="left")

        self.lbl_status = tk.Label(left, text="就绪", font=self.ui, bg=COLOR_BG,
                                   fg=COLOR_MUTED, anchor="w")
        self.lbl_status.pack(fill="x")
        self.lbl_cond = tk.Label(left, text="", font=_ui_font(root, 9), bg=COLOR_BG,
                                 fg=COLOR_MUTED, anchor="w", wraplength=350, justify="left")
        self.lbl_cond.pack(fill="x", pady=(4, 4))

        box = tk.Frame(left, bg=COLOR_CARD, highlightbackground="#e5e7eb", highlightthickness=1)
        box.pack(fill="both", expand=True, pady=(4, 0))
        self.txt = tk.Text(box, wrap="word", font=_ui_font(root, 9), bg=COLOR_CARD,
                           fg=COLOR_TEXT, bd=0, padx=10, pady=8, height=22)
        sb = tk.Scrollbar(box, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)
        self.txt.insert("1.0", "点「测粗糙度」：会把视野按 256px 网格分区，每个区与参考库比对。")
        self.txt.configure(state="disabled")

        self.canvas = tk.Canvas(right, bg=COLOR_CANVAS, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        if args.image:
            self._load_image_sync(args.image)
        else:
            self.src = RoughSource(args)
            self.src.start()
            self._set_status("打开相机…", COLOR_BUSY)
        self.root.after(30, self._poll)

    # ---- 控件 ----
    def _button(self, parent, text, command, primary=False):
        return tk.Button(parent, text=text, command=command, font=self.ui,
                         bg=COLOR_BUSY if primary else "#e5e7eb",
                         fg="white" if primary else COLOR_TEXT,
                         activebackground="#1e40af" if primary else "#d1d5db",
                         activeforeground="white" if primary else COLOR_TEXT,
                         relief="flat", padx=12, pady=6, cursor="hand2", bd=0)

    def _set_status(self, text, color=COLOR_MUTED):
        self.lbl_status.configure(text=text, fg=color)

    def _show_image(self, buf):
        if not buf:
            return
        self._photo = tk.PhotoImage(data=base64.b64encode(buf))
        w, h = self._photo.width(), self._photo.height()
        cw = max(self.canvas.winfo_width(), VIEW_W)
        ch = max(self.canvas.winfo_height(), VIEW_H)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo)

    # ---- 交互 ----
    def do_measure(self):
        if self.src is None:
            return
        self.frozen = False
        self.btn_measure.configure(state="disabled")
        self._set_status("测量中…", COLOR_BUSY)
        self.src.request()

    def toggle_pause(self):
        if self.src is None:
            return
        if self.src.paused.is_set():
            self.src.paused.clear()
            self.btn_pause.configure(text="暂停预览")
            self.frozen = False
            self._set_status("预览中", COLOR_MUTED)
        else:
            self.src.paused.set()
            self.btn_pause.configure(text="继续预览")
            self._set_status("预览已暂停", COLOR_MUTED)

    def open_image(self):
        path = filedialog.askopenfilename(
            title="选一张表面照片",
            filetypes=[("图片", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")])
        if path:
            self._load_image_sync(path)

    def _load_image_sync(self, path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            self._set_status(f"读不了图片：{path}", COLOR_BAD)
            return
        self._set_status("分析图片…", COLOR_BUSY)
        self.root.update_idletasks()
        try:
            res = roughness.run_roughness_on_frame(img, self.args)
        except Exception as e:
            self._set_status(f"失败：{e}", COLOR_BAD)
            return
        self._render(res, _encode(res.debug_img, VIEW_W))

    # ---- 轮询 ----
    def _poll(self):
        if self.src is not None:
            try:
                while True:
                    kind, payload = self.src.event_q.get_nowait()
                    if kind == "opened":
                        self._set_status(f"相机就绪（曝光 {payload:.0f}us）"
                                         if payload else "相机就绪", COLOR_MUTED)
                    elif kind == "roughness":
                        self._render(*payload)
                    elif kind == "error":
                        self._show_error(payload)
            except Empty:
                pass
            if not self.frozen:
                try:
                    buf = self.src.preview_q.get_nowait()
                    if buf:
                        self._show_image(buf)
                except Empty:
                    pass
        self.root.after(30, self._poll)

    # ---- 结果 ----
    def _render(self, res, thumb):
        self.btn_measure.configure(state="normal")
        self.frozen = True
        self.full_img = res.debug_img
        if thumb:
            self._show_image(thumb)
        cond = res.condition or {}
        bits = ["0.3×"]
        if cond.get("exposure_us"):
            bits.append(f"曝光 {cond['exposure_us']:.0f}us")
        if cond.get("mean") is not None:
            bits.append(f"均值 {cond['mean']:.0f}")
        bits.append("条件匹配" if res.same_cond else "条件不符：只用几何+尺度")
        self.lbl_cond.configure(text=" / ".join(bits),
                                fg=COLOR_MUTED if res.same_cond else COLOR_WARN)
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", "\n".join(res.lines))
        self.txt.configure(state="disabled")
        if res.regions:
            main = res.regions[0]
            color = COLOR_OK if main.tier == "同类" else (
                COLOR_WARN if main.tier.startswith("中间") else COLOR_BAD)
            self._set_status(f"完成：{len(res.regions)} 个区，主区最接近 {main.nearest_id}",
                             color)
        else:
            self._set_status("没找到可测的纹理区", COLOR_BAD)

    def _show_error(self, exc):
        self.btn_measure.configure(state="normal")
        msg = str(exc)
        if "0x80000203" in msg:
            msg = "相机被占用：先关掉 MVS 或另一个测量窗口（相机是独占资源）"
        self._set_status(msg, COLOR_BAD)
        self.txt.configure(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", "失败：\n" + msg)
        self.txt.configure(state="disabled")


def main():
    ap = argparse.ArgumentParser(description="粗糙度样本比对 GUI（不报 Ra）")
    ap.add_argument("--image", help="直接分析一张已有照片（不开相机）")
    ap.add_argument("--refs", help="参考库 JSON 路径（默认 models/roughness_refs.json）")
    args = ap.parse_args()
    if args.refs and hasattr(config, "ROUGHNESS"):
        config.ROUGHNESS["refs_path"] = args.refs
    os.chdir(PROJECT_ROOT)
    root = tk.Tk()
    try:
        RoughWindow(root, args)
        root.mainloop()
    except Exception as e:
        print(f"GUI 启动失败：{e}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
