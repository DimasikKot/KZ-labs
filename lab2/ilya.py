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
        self.canvas.bind("<Button-1>", self.on_motion)  # Motion

        panel = tk.Frame(self.root, padx=5, pady=5)
        panel.grid(row=0, column=1, sticky="ns")
        panel.columnconfigure(0, weight=1, uniform="col")
        panel.columnconfigure(1, weight=1, uniform="col")

        # верхние одиночные кнопки (на всю ширину панели, 2 столбца)
        top_buttons = [
            ("1) Загрузить изображение", self.load_image),
            ("2) Ч/б, каналы и гистограммы", self.show_channels),
            ("8) Сохранить текущее", self.save_image),
            ("6) Профиль строки (исходное)", self.show_row_profile),
            ("Сбросить к исходному", self.reset_image),
            ("7) Карта контрастности", self.show_contrast_map),
        ]
        for i, (text, cmd) in enumerate(top_buttons):
            tk.Button(panel, text=text, command=cmd).grid(
                row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2
            )

        row = (len(top_buttons) + 1) // 2  # начинаем ниже кнопок

        # статистика на всю ширину
        tk.Label(panel, text="3) Статистика под курсором:", anchor="w").grid(
            row=row, column=0, columnspan=2, sticky="ew", pady=(10, 0)
        )
        row += 1
        tk.Label(
            panel,
            textvariable=self.stats_var,
            justify="left",
            font=("Consolas", 10),
            anchor="nw",
            relief="sunken",
            bg="white",
        ).grid(row=row, column=0, columnspan=2, sticky="ew", ipady=5)
        row += 1

        # группы в 2 столбца
        groups = []  # список (title, builder)

        f1 = tk.LabelFrame(panel, text="5.a) Яркость: глобально / каналы")
        tk.Button(
            f1, text="Яркость +10", command=lambda: self.adjust_brightness(10)
        ).pack(fill="x")
        tk.Button(
            f1, text="Яркость -10", command=lambda: self.adjust_brightness(-10)
        ).pack(fill="x")
        for name, idx in [("R", 0), ("G", 1), ("B", 2)]:
            fr = tk.Frame(f1)
            fr.pack(fill="x")
            tk.Label(fr, text=name, width=2).pack(side="left")
            tk.Button(
                fr, text="+10", command=lambda i=idx: self.adjust_channel(i, 10)
            ).pack(side="left")
            tk.Button(
                fr, text="-10", command=lambda i=idx: self.adjust_channel(i, -10)
            ).pack(side="left")
        groups.append(f1)

        f2 = tk.LabelFrame(panel, text="5.b) Контрастность")
        tk.Button(
            f2, text="Повысить (*1.2)", command=lambda: self.adjust_contrast(1.2)
        ).pack(fill="x")
        tk.Button(
            f2, text="Понизить (*0.8)", command=lambda: self.adjust_contrast(0.8)
        ).pack(fill="x")
        groups.append(f2)

        f3 = tk.LabelFrame(panel, text="5.c) Негатив")
        tk.Button(f3, text="Негатив всего", command=self.negative_all).pack(fill="x")
        for name, idx in [("R", 0), ("G", 1), ("B", 2)]:
            tk.Button(
                f3,
                text=f"Негатив {name}",
                command=lambda i=idx: self.negative_channel(i),
            ).pack(fill="x")
        groups.append(f3)

        f4 = tk.LabelFrame(panel, text="5.d) Обмен каналов")
        tk.Button(f4, text="R <-> G", command=lambda: self.swap_channels(0, 1)).pack(
            fill="x"
        )
        tk.Button(f4, text="G <-> B", command=lambda: self.swap_channels(1, 2)).pack(
            fill="x"
        )
        tk.Button(f4, text="R <-> B", command=lambda: self.swap_channels(0, 2)).pack(
            fill="x"
        )
        groups.append(f4)

        f5 = tk.LabelFrame(panel, text="5.e) Отражение")
        tk.Button(f5, text="По горизонтали", command=self.mirror_horizontal).pack(
            fill="x"
        )
        tk.Button(f5, text="По вертикали", command=self.mirror_vertical).pack(fill="x")
        groups.append(f5)

        f6 = tk.LabelFrame(panel, text="5.f) Удаление шума (размытие)")
        tk.Button(f6, text="4-связность", command=lambda: self.blur(4)).pack(fill="x")
        tk.Button(f6, text="8-связность", command=lambda: self.blur(8)).pack(fill="x")
        groups.append(f6)

        f7 = tk.LabelFrame(panel, text="5.g) Гамма-коррекция")
        tk.Button(
            f7, text="Gamma 0.8 (светлее)", command=lambda: self.gamma_correction(0.8)
        ).pack(fill="x")
        tk.Button(
            f7, text="Gamma 1.2 (темнее)", command=lambda: self.gamma_correction(1.2)
        ).pack(fill="x")
        groups.append(f7)

        # раскладываем группы по 2 в ряд
        for i, grp in enumerate(groups):
            grp.grid(row=row + i // 2, column=i % 2, sticky="nsew", padx=2, pady=4)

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

    # 2) ч/б представление изображения и три его цветовых составляющих и их гистограммы
    def show_channels(self):
        if self.current_pixels is None:
            return

        gray_pixels = [
            [((r + g + b) // 3,) * 3 for (r, g, b) in row]
            for row in self.current_pixels
        ]
        self.show_image_window("Ч/б представление (яркость)", gray_pixels)

        hist_gray = [0] * 256
        for row in gray_pixels:
            for px in row:
                hist_gray[px[0]] += 1
        self.show_histogram_window("Гистограмма яркости", hist_gray, "black")

        for idx, name, color in [(0, "R", "red"), (1, "G", "green"), (2, "B", "blue")]:
            ch_pixels = []
            hist = [0] * 256
            for row in self.current_pixels:
                new_row = []
                for px in row:
                    c = [0, 0, 0]
                    c[idx] = px[idx]
                    new_row.append(tuple(c))
                    hist[px[idx]] += 1
                ch_pixels.append(new_row)

            self.show_image_window(f"Канал {name}", ch_pixels, channel_idx=idx)
            self.show_histogram_window(f"Гистограмма {name}", hist, color)

    # 2 def) изображение
    def show_image_window(self, title, pixels, channel_idx=None):
        top = tk.Toplevel(self.root)
        top.title(title)

        # исходный "цветной" вариант канала — сохраняем для переключения
        if channel_idx is not None:
            color_pixels = pixels  # уже (v,0,0) / (0,v,0) / (0,0,v)
            gray_pixels = [
                [((px[channel_idx],) * 3) for px in row] for row in color_pixels
            ]
        else:
            color_pixels = gray_pixels = pixels

        canvas = tk.Canvas(top, bg="gray")
        canvas.pack(fill="both", expand=True)

        state = {"gray": tk.BooleanVar(value=False), "photo": None}

        def redraw(*_):
            src = gray_pixels if state["gray"].get() else color_pixels
            pil = pixels_to_pil(src)
            photo = ImageTk.PhotoImage(pil)
            canvas.delete("all")
            canvas.config(
                width=pil.width,
                height=pil.height,
                scrollregion=(0, 0, pil.width, pil.height),
            )
            canvas.create_image(0, 0, anchor="nw", image=photo)
            state["photo"] = photo  # держим ссылку, иначе Tk её съест
            canvas.image = photo  # type: ignore

        if channel_idx is not None:
            cb = tk.Checkbutton(
                top, text="Серый вид", variable=state["gray"], command=redraw
            )
            cb.pack(anchor="w", padx=4, pady=2)

        redraw()

    # 2 def) гистограмма яркости
    def show_histogram_window(self, title, hist, color):
        top = tk.Toplevel(self.root)
        top.title(title)
        w, h = 512, 256
        canvas = tk.Canvas(top, width=w, height=h, bg="white")
        canvas.pack()

        maxv = max(hist) if max(hist) > 0 else 1
        for i in range(256):
            x = i * 2
            y = h - int(hist[i] / maxv * (h - 20))
            canvas.create_line(x, h, x, y, fill=color)
        canvas.create_text(10, 10, anchor="nw", text=f"max = {max(hist)}")

    # 3) двигая мышь внутри изображения, для текущего пикселя р вычислить и отобразить
    """
    a) внешнюю рамку (см. пояснение ниже) квадратного окна W размера 11*11 вокруг пикселя р 
    (т. е. р будет центральной точкой этого окна);

    b) (над этим окном отобразить) координаты пикселя р под
    курсором мыши и значения компонентов RGB изображения в этой точке;

    c) (под этим окном отобразить) интенсивность [R(p) + G(p) + В(р)]/3 в точке р;

    d) (под интенсивностью отобразить) среднее 𝜇𝑊𝑝 и стандартное отклонение 𝑠𝑊𝑝;
    """

    def on_motion(self, event):
        if self.current_pixels is None:
            return

        x = int(self.canvas.canvasx(event.x))
        y = int(self.canvas.canvasy(event.y))

        if 0 <= x < self.img_w and 0 <= y < self.img_h:
            r, g, b = self.current_pixels[y][x]
            intensity = (r + g + b) // 3  # яркость

            vals = []  # для вычисления среднего и стандартного отклонения
            for dy in range(-5, 6):
                for dx in range(-5, 6):
                    xx = min(
                        max(x + dx, 0), self.img_w - 1
                    )  # ограничение по горизонтали (чтобы не выбрать несуществующие пиксели)
                    yy = min(max(y + dy, 0), self.img_h - 1)
                    q = self.current_pixels[yy][xx]  # выбор пикселя
                    vals.append((q[0] + q[1] + q[2]) // 3)  # яркость

            mean = sum(vals) / len(vals)  # среднее
            variance = sum((v - mean) ** 2 for v in vals) / len(vals) # дисперсия - это мера разброса данных относительно их среднего значения
            std = math.sqrt(variance)  # среднеквадратичное отклонение (стандартное)

            self.stats_var.set(
                f"x={x}, y={y}\n"
                f"RGB=({r}, {g}, {b})\n"
                f"I = (R+G+B)/3 = {intensity}\n"
                f"μ по окну 11*11 = {mean:.2f}\n"
                f"σ по окну 11*11 = {std:.2f}"
            )

            if self.rect_id:
                self.canvas.delete(self.rect_id)
            # Внешняя рамка 13*13 вокруг окна 11*11
            self.rect_id = self.canvas.create_rectangle(
                x - 6, y - 6, x + 6, y + 6, outline="yellow", width=2
            )
        else:
            self.stats_var.set("")
            if self.rect_id:
                self.canvas.delete(self.rect_id)
                self.rect_id = None

    # 5.a) выполнять изменение яркости изображения;
    def adjust_brightness(self, delta):
        if self.current_pixels is None:
            return
        for y in range(self.img_h):
            row = self.current_pixels[y]
            for x in range(self.img_w):
                r, g, b = row[x]
                row[x] = (clamp(r + delta), clamp(g + delta), clamp(b + delta))
        self.display_current()

    # 5.a) выполнять изменение яркости конкретного канала;
    def adjust_channel(self, idx, delta):
        if self.current_pixels is None:
            return
        for y in range(self.img_h):
            row = self.current_pixels[y]
            for x in range(self.img_w):
                px = list(row[x])
                px[idx] = clamp(px[idx] + delta)
                row[x] = tuple(px)
        self.display_current()

    # 5.b) выполнять изменение контрастности;
    # линейное преобразование относительно середины диапазона 128
    def adjust_contrast(self, k):
        if self.current_pixels is None:
            return
        for y in range(self.img_h):
            row = self.current_pixels[y]
            for x in range(self.img_w):
                r, g, b = row[x]
                row[x] = (
                    clamp(128 + (r - 128) * k),
                    clamp(128 + (g - 128) * k),
                    clamp(128 + (b - 128) * k),
                )
        self.display_current()

    # 5.c) выполнять инверсию всех каналов;
    def negative_all(self):
        if self.current_pixels is None:
            return
        for y in range(self.img_h):
            row = self.current_pixels[y]
            for x in range(self.img_w):
                r, g, b = row[x]
                row[x] = (255 - r, 255 - g, 255 - b)
        self.display_current()

    # 5.c) выполнять инверсию определенного канала;
    def negative_channel(self, idx):
        if self.current_pixels is None:
            return
        for y in range(self.img_h):
            row = self.current_pixels[y]
            for x in range(self.img_w):
                px = list(row[x])
                px[idx] = 255 - px[idx]
                row[x] = tuple(px)
        self.display_current()

    # 5.d) выполнять перестановку каналов R и G;
    def swap_channels(self, a, b):
        if self.current_pixels is None:
            return
        for y in range(self.img_h):
            row = self.current_pixels[y]
            for x in range(self.img_w):
                px = list(row[x])
                px[a], px[b] = px[b], px[a]
                row[x] = tuple(px)
        self.display_current()

    # 5.e) выполнять симметричное отображение изображения по горизонтали или вертикали;
    def mirror_horizontal(self):
        if self.current_pixels is None:
            return
        for y in range(self.img_h):
            self.current_pixels[y] = self.current_pixels[y][::-1]
        self.display_current()

    # 5.e)
    def mirror_vertical(self):
        if self.current_pixels is None:
            return
        self.current_pixels = self.current_pixels[::-1]
        self.display_current()

    # 5.f) выполнять удаление шума методом размытия изображения
    # (заменой значения пикселя средним значением его и соседей по моделям 4- и 8-связности);
    def blur(self, conn):
        if self.current_pixels is None:
            return

        if conn == 4:
            offsets = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
        else:
            offsets = [
                (0, 0),
                (-1, -1),
                (0, -1),
                (1, -1),
                (-1, 0),
                (1, 0),
                (-1, 1),
                (0, 1),
                (1, 1),
            ]

        new_pixels = [[(0, 0, 0) for _ in range(self.img_w)] for _ in range(self.img_h)]

        for y in range(self.img_h):
            for x in range(self.img_w):
                sr = sg = sb = 0
                cnt = 0
                for dx, dy in offsets:
                    xx = min(max(x + dx, 0), self.img_w - 1)
                    yy = min(max(y + dy, 0), self.img_h - 1)
                    r, g, b = self.current_pixels[yy][xx]
                    sr += r
                    sg += g
                    sb += b
                    cnt += 1
                new_pixels[y][x] = (sr // cnt, sg // cnt, sb // cnt)

        self.current_pixels = new_pixels
        self.display_current()

    # 5.g) коррекция гамма
    def gamma_correction(self, gamma):
        if self.current_pixels is None:
            return

        # Создание таблицы подстановки, возводим в степень значение 0..1.0 и умножаем на 255
        lut = [clamp(255.0 * ((i / 255.0) ** gamma)) for i in range(256)]

        for y in range(self.img_h):
            row = self.current_pixels[y]
            for x in range(self.img_w):
                r, g, b = row[x]
                row[x] = (lut[r], lut[g], lut[b])
        self.display_current()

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

    # 6) профиль яркости по любой пиксельной строке
    def show_row_profile(self):
        if self.original_pixels is None:
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение.")
            return

        row = simpledialog.askinteger(
            "Профиль строки",
            f"Номер строки (0..{self.img_h - 1}):",
            minvalue=0,
            maxvalue=self.img_h - 1,
        )
        if row is None:
            return

        top = tk.Toplevel(self.root)
        top.title(f"Профиль яркости строки {row}")
        w = max(512, self.img_w + 60)
        h = 300
        canvas = tk.Canvas(top, width=w, height=h, bg="white")
        canvas.pack()

        canvas.create_line(40, h - 30, w - 10, h - 30, fill="black")
        canvas.create_line(40, 10, 40, h - 30, fill="black")

        vals = []
        for x in range(self.img_w):
            r, g, b = self.current_pixels[row][x]
            vals.append((r + g + b) // 3)

        for x in range(1, self.img_w):
            x1 = 40 + int((x - 1) * (w - 50) / max(1, self.img_w - 1))
            y1 = h - 30 - int(vals[x - 1] * (h - 50) / 255)
            x2 = 40 + int(x * (w - 50) / max(1, self.img_w - 1))
            y2 = h - 30 - int(vals[x] * (h - 50) / 255)
            canvas.create_line(x1, y1, x2, y2, fill="blue")

        canvas.create_text(45, 15, anchor="nw", text=f"Строка {row}, яркость 0..255")

    # 7) показать карту контрастности
    # возможность самому выбрать формулу расчёта контрастности
    # (по 4 соседям, по 8 соседям, по окну с задаваемым размером)
    def show_contrast_map(self):
        if self.current_pixels is None:
            return

        top = tk.Toplevel(self.root)
        top.title("Карта контрастности")

        tk.Label(top, text="Формула контрастности:").pack(anchor="w")
        var = tk.StringVar(value="4")
        tk.Radiobutton(top, text="По 4 соседям", variable=var, value="4").pack(
            anchor="w"
        )
        tk.Radiobutton(top, text="По 8 соседям", variable=var, value="8").pack(
            anchor="w"
        )
        tk.Radiobutton(top, text="По окну", variable=var, value="w").pack(anchor="w")

        tk.Label(top, text="Размер окна (нечётное число):").pack(anchor="w")
        size_var = tk.StringVar(value="3")
        tk.Entry(top, textvariable=size_var, width=8).pack(anchor="w")

        def compute():
            formula = var.get()

            if formula == "4":
                offsets = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
            elif formula == "8":
                offsets = [
                    (0, 0),
                    (-1, -1),
                    (0, -1),
                    (1, -1),
                    (-1, 0),
                    (1, 0),
                    (-1, 1),
                    (0, 1),
                    (1, 1),
                ]
            else:
                try:
                    size = int(size_var.get())
                    if size < 1:
                        size = 1
                except ValueError:
                    size = 3
                r = size // 2
                offsets = [
                    (dx, dy) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
                ]

            out = [[(0, 0, 0) for _ in range(self.img_w)] for _ in range(self.img_h)]

            for y in range(self.img_h):
                for x in range(self.img_w):
                    vals = []
                    for dx, dy in offsets:
                        xx = min(max(x + dx, 0), self.img_w - 1)
                        yy = min(max(y + dy, 0), self.img_h - 1)
                        r, g, b = self.current_pixels[yy][xx]
                        vals.append((r + g + b) // 3)

                    c = clamp(max(vals) - min(vals))
                    out[y][x] = (c, c, c)

            self.show_image_window("Карта контрастности", out)
            top.destroy()

        tk.Button(top, text="Построить", command=compute).pack(pady=5)


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageLabApp(root)
    root.mainloop()
