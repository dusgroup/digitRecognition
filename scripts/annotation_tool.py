"""Lightweight manual YOLO annotation GUI for the 13 unlabeled test images.

The course repository recommends LabelImg. The installed LabelImg/Qt build on
this machine crashed inside the canvas while drawing, including with pip Qt.
This small Tkinter tool provides the same manual workflow without that issue:
select a class with keys 1-6, drag a tight box around the digit, and the YOLO
label is saved immediately. Right/Left change image, Backspace undoes a box.
"""
import os
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk


ROOT = Path(os.environ.get("DSH_WORK_DIR", Path(__file__).resolve().parents[2]))
INPUT = ROOT / "annotation_input"
OUTPUT = ROOT / "annotation_output"
DISPLAY_W, DISPLAY_H = 1200, 900
COLORS = ["#ff3b30", "#ff9500", "#ffd60a", "#34c759", "#00c7be", "#0a84ff"]
CLASS_NAMES = ["1", "2", "3", "4", "5", "6"]


class Annotator:
    def __init__(self, root):
        self.root = root
        self.images = sorted(INPUT.glob("*.png"))
        self.index = 0
        self.active_class = 0
        self.boxes = []
        self.dirty = False
        self.start = None
        self.preview_rect = None
        self.photo = None

        root.title("Digit Annotator 1-6")
        root.geometry("1500x920+10+10")
        root.configure(bg="#111827")
        root.resizable(False, False)
        root.protocol("WM_DELETE_WINDOW", self.close)

        side = tk.Frame(root, width=250, height=920, bg="#111827")
        side.pack(side="left", fill="y")
        side.pack_propagate(False)
        tk.Label(side, text="数字 1–6 人工标注", font=("Microsoft YaHei UI", 18, "bold"),
                 fg="white", bg="#111827").pack(pady=(20, 4))
        tk.Label(side, text="YOLO 目标检测 · 手动框选", font=("Microsoft YaHei UI", 10),
                 fg="#9ca3af", bg="#111827").pack()

        tk.Label(side, text="当前类别（数字键 1–6 切换）", font=("Microsoft YaHei UI", 10),
                 fg="#d1d5db", bg="#111827").pack(pady=(20, 6))
        self.class_labels = []
        for i, name in enumerate(CLASS_NAMES):
            row = tk.Frame(side, bg="#1f2937", highlightthickness=2,
                           highlightbackground="#1f2937")
            row.pack(fill="x", padx=22, pady=3)
            tk.Label(row, text="  %d  " % (i + 1), font=("Consolas", 16, "bold"),
                     fg="#111827", bg=COLORS[i]).pack(side="left")
            tk.Label(row, text="  数字 %s   class_id = %d" % (name, i),
                     font=("Microsoft YaHei UI", 10), fg="white", bg="#1f2937").pack(side="left")
            self.class_labels.append(row)

        help_frame = tk.Frame(side, bg="#1f2937")
        help_frame.pack(fill="x", padx=20, pady=(18, 8))
        tk.Label(help_frame, text="操作说明", font=("Microsoft YaHei UI", 11, "bold"),
                 fg="#93c5fd", bg="#1f2937").pack(anchor="w", padx=10, pady=(8, 2))
        tips = ("① 按数字键选择类别\n② 在数字外围拖动鼠标画框\n③ 松手即保存 YOLO 标签\n"
                "→ / ←  下一张 / 上一张\nBackspace  撤销本图最后一个框\nCtrl+S  手动保存")
        tk.Label(help_frame, text=tips, justify="left", font=("Microsoft YaHei UI", 10),
                 fg="#d1d5db", bg="#1f2937").pack(anchor="w", padx=10, pady=(0, 8))

        self.status = tk.Label(side, text="", justify="left", wraplength=220,
                               font=("Microsoft YaHei UI", 10), fg="#fde68a", bg="#111827")
        self.status.pack(anchor="w", padx=22, pady=10)
        self.filename_label = tk.Label(side, text="", justify="left", wraplength=220,
                                       font=("Microsoft YaHei UI", 9), fg="#9ca3af", bg="#111827")
        self.filename_label.pack(anchor="w", padx=22)

        self.canvas = tk.Canvas(root, width=1250, height=920, bg="#030712",
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.mouse_down)
        self.canvas.bind("<B1-Motion>", self.mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self.mouse_up)
        root.bind("<Key>", self.key_down)
        self.show_image()

    @property
    def label_path(self):
        return OUTPUT / (self.images[self.index].stem + ".txt")

    def show_image(self):
        self.boxes = []
        self.dirty = False
        self.canvas.delete("all")
        self.photo = ImageTk.PhotoImage(
            Image.open(self.images[self.index]).convert("RGB").resize((DISPLAY_W, DISPLAY_H), Image.Resampling.LANCZOS))
        self.off_x = (1250 - DISPLAY_W) // 2
        self.off_y = (920 - DISPLAY_H) // 2
        self.canvas.create_image(self.off_x, self.off_y, image=self.photo, anchor="nw")
        if self.label_path.exists():
            for line in self.label_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 5:
                    c = int(parts[0])
                    cx, cy, w, h = map(float, parts[1:])
                    self.boxes.append((c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        self.redraw_boxes()
        self.refresh_status()

    def redraw_boxes(self):
        self.canvas.delete("saved")
        for n, (c, x1, y1, x2, y2) in enumerate(self.boxes, 1):
            a = (self.off_x + x1 * DISPLAY_W, self.off_y + y1 * DISPLAY_H,
                 self.off_x + x2 * DISPLAY_W, self.off_y + y2 * DISPLAY_H)
            self.canvas.create_rectangle(*a, outline=COLORS[c], width=3, tags="saved")
            label_x = max(self.off_x + 2, min(a[0], a[2]))
            label_y = max(self.off_y + 2, min(a[1], a[3]) - 22)
            item = self.canvas.create_text(label_x + 3, label_y + 1, text=str(c + 1), anchor="nw",
                                           fill="white", font=("Consolas", 14, "bold"), tags="saved")
            bb = self.canvas.bbox(item)
            bg = self.canvas.create_rectangle(bb[0] - 4, bb[1] - 1, bb[2] + 4, bb[3] + 1,
                                               fill=COLORS[c], outline="", tags="saved")
            self.canvas.tag_lower(bg, item)

    def refresh_status(self):
        for i, row in enumerate(self.class_labels):
            row.configure(highlightbackground="#fde68a" if i == self.active_class else "#1f2937")
        self.status.configure(text="图像 %d / %d\n当前类别：数字 %s\n已标注：%d 个框%s" % (
            self.index + 1, len(self.images), CLASS_NAMES[self.active_class],
            len(self.boxes), "  （已保存）" if self.dirty else ""))
        self.filename_label.configure(text=self.images[self.index].name)
        self.root.title("Digit Annotator 1-6  |  %s  [%d/%d]" % (
            self.images[self.index].stem, self.index + 1, len(self.images)))

    def save(self):
        lines = []
        for c, x1, y1, x2, y2 in self.boxes:
            cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
            lines.append("%d %.6f %.6f %.6f %.6f" % (c, cx, cy, w, h))
        self.label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        self.dirty = False
        self.refresh_status()

    def mouse_down(self, event):
        x, y = event.x, event.y
        if not (self.off_x <= x < self.off_x + DISPLAY_W and self.off_y <= y < self.off_y + DISPLAY_H):
            return
        self.start = (x, y)
        self.preview_rect = self.canvas.create_rectangle(x, y, x, y, outline=COLORS[self.active_class],
                                                          width=2, dash=(5, 3), tags="preview")

    def mouse_move(self, event):
        if self.start is None or self.preview_rect is None:
            return
        x = max(self.off_x, min(self.off_x + DISPLAY_W, event.x))
        y = max(self.off_y, min(self.off_y + DISPLAY_H, event.y))
        self.canvas.coords(self.preview_rect, self.start[0], self.start[1], x, y)

    def mouse_up(self, event):
        if self.start is None:
            return
        x = max(self.off_x, min(self.off_x + DISPLAY_W, event.x))
        y = max(self.off_y, min(self.off_y + DISPLAY_H, event.y))
        sx, sy = self.start
        self.start = None
        self.canvas.delete("preview")
        self.preview_rect = None
        if abs(x - sx) < 4 or abs(y - sy) < 4:
            return
        x1, x2 = sorted(((sx - self.off_x) / DISPLAY_W, (x - self.off_x) / DISPLAY_W))
        y1, y2 = sorted(((sy - self.off_y) / DISPLAY_H, (y - self.off_y) / DISPLAY_H))
        self.boxes.append((self.active_class, x1, y1, x2, y2))
        self.redraw_boxes()
        self.save()

    def key_down(self, event):
        key = event.keysym
        if key in ("1", "2", "3", "4", "5", "6"):
            self.active_class = int(key) - 1
            self.refresh_status()
        elif key in ("Right", "Next"):
            self.next_image()
        elif key in ("Left", "Prior"):
            self.previous_image()
        elif key in ("BackSpace",):
            if self.boxes:
                self.boxes.pop()
                self.redraw_boxes()
                self.save()
        elif key.lower() == "s" and (event.state & 0x4):
            self.save()

    def next_image(self):
        if self.index < len(self.images) - 1:
            self.index += 1
            self.show_image()

    def previous_image(self):
        if self.index > 0:
            self.index -= 1
            self.show_image()

    def close(self):
        self.root.destroy()


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    application = tk.Tk()
    Annotator(application)
    application.mainloop()
