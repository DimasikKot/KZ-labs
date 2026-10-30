import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
from PIL import Image, ImageTk
import math
import copy


# ограничение диапазона яркости
def clamp(v):
    if v < 0:
        return 0
    if v > 255:
        return 255
    return int(v)


# преобразование изображения в список пикселей
def pil_to_pixels(img):
    w, h = img.size
    pix = img.load()
    return [[pix[x, y] for x in range(w)] for y in range(h)]


# преобразование списка пикселей в изображение
def pixels_to_pil(pixels):
    h = len(pixels)
    w = len(pixels[0]) if h else 0
    img = Image.new("RGB", (w, h))
    flat = []
    for y in range(h):
        for x in range(w):
            flat.append(pixels[y][x])
    img.putdata(flat)
    return img


class ImageLabApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Задание 2")
        self.original_pixels = None
        self.current_pixels = None
        self.img_w = 0
        self.img_h = 0
        self.photo = None
        self.rect_id = None
        self.stats_var = tk.StringVar()
        self.build_ui()

    def build_ui(self):
        self.root.rowconfigure(0, weight=1)
        self.root.columnconfigure(0, weight=1)

        img_frame = tk.Frame(self.root)
        img_frame.grid(row=0, column=0, sticky="nsew")
        img_frame.rowconfigure(0, weight=1)
        img_frame.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(img_frame, bg="gray")
        hbar = tk.Scrollbar(img_frame, orient="horizontal", command=self.canvas.xview)
        vbar = tk.Scrollbar(img_frame, orient="vertical", command=self.canvas.yview)
        self.canvas.config(xscrollcommand=hbar.set, yscrollcommand=vbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        hbar.grid(row=1, column=0, sticky="ew")
        vbar.grid(row=0, column=1, sticky="ns")

        panel = tk.Frame(self.root, padx=5, pady=5)
        panel.grid(row=0, column=1, sticky="ns")
        panel.columnconfigure(0, weight=1, uniform="col")
        panel.columnconfigure(1, weight=1, uniform="col")

        # верхние одиночные кнопки (на всю ширину панели, 2 столбца)
        top_buttons = [
            ("Загрузить изображение", self.load_image),
            ("Сохранить текущее", self.save_image),
            ("Сбросить к исходному", self.reset_image),
        ]
        for i, (text, cmd) in enumerate(top_buttons):
            tk.Button(panel, text=text, command=cmd).grid(
                row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2
            )

        row = (len(top_buttons) + 1) // 2  # начинаем ниже кнопок

    # 1) загрузить изображение
    def load_image(self):
        fname = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                ("Изображения", "*.bmp *.png *.tif *.tiff"),
                ("Все файлы", "*.*"),
            ],
        )
        if not fname:
            return
        img = Image.open(fname).convert("RGB")
        self.img_w, self.img_h = img.size
        self.original_pixels = pil_to_pixels(img)
        self.current_pixels = copy.deepcopy(self.original_pixels)
        self.display_current()

    # 1) сбросить изображение
    def reset_image(self):
        if self.original_pixels is None:
            return
        self.current_pixels = copy.deepcopy(self.original_pixels)
        self.display_current()

    # 1) перерисовка
    def display_current(self):
        if self.current_pixels is None:
            return
        pil = pixels_to_pil(self.current_pixels)
        self.photo = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.config(scrollregion=(0, 0, pil.width, pil.height))
        self.rect_id = None

    # 8) сохранение
    def save_image(self):
        if self.current_pixels is None:
            messagebox.showwarning("Нет изображения", "Нечего сохранять.")
            return

        fname = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("BMP", "*.bmp"), ("TIFF", "*.tiff")],
        )
        if not fname:
            return

        pixels_to_pil(self.current_pixels).save(fname)
        messagebox.showinfo("Сохранение", f"Файл сохранён:\n{fname}")


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageLabApp(root)
    root.mainloop()
