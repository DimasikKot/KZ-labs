import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox, ttk
from PIL import Image, ImageTk
import math
import copy
import re
import threading


# ============================================================
# Общие вспомогательные функции
# ============================================================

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


# ============================================================
# Функции для градационных (ч/б) изображений.
# Все фильтры задания 4 считаются по яркости, результат
# возвращается в градациях серого и потом переводится в RGB.
# ============================================================

# перевод RGB-изображения в градации серого
def rgb_to_gray(pixels):
    """Интенсивность каждого пикселя — среднее арифметическое каналов R,G,B."""
    return [
        [(r + g + b) // 3 for (r, g, b) in row] for row in pixels
    ]


# перевод градаций серого в RGB (одинаковые каналы)
def gray_to_rgb(gray):
    """Каждое значение яркости v превращается в пиксель (v,v,v)."""
    return [[(v, v, v) for v in row] for row in gray]


# ------------------------------------------------------------
# Свёртка с матрицей произвольного размера (п.2 задания)
# ------------------------------------------------------------

def convolve2d(gray, kernel):
    """Свёртка градационного изображения с матрицей kernel (список списков float).

    Для каждого пикселя (x,y) результат — взвешенная сумма яркостей
    окрестности: out[y][x] = sum( kernel[ky][kx] * gray[y+ky-r][x+kx-r] ),
    где r = n//2 — радиус матрицы n*n.

    Пиксели за границей изображения заменяются ближайшим
    существующим (режим дублирования края), чтобы окно всегда
    было полным.

    Возвращает матрицу float БЕЗ обрезки диапазона — отрицательные
    и большие значения сохраняются, их обрабатывает вызывающий код.
    """
    h = len(gray)
    w = len(gray[0])
    n = len(kernel)
    r = n // 2

    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        orow = out[y]
        # для каждой строки заранее считаем индексы соседних строк с учётом края
        yidx = [min(max(y + ky - r, 0), h - 1) for ky in range(n)]
        for x in range(w):
            acc = 0.0
            for ky in range(n):
                grow = gray[yidx[ky]]
                krow = kernel[ky]
                for kx in range(n):
                    xx = x + kx - r
                    if xx < 0:
                        xx = 0
                    elif xx >= w:
                        xx = w - 1
                    acc += krow[kx] * grow[xx]
            orow[x] = acc
    return out


def float_result_to_gray(vals, norm_sum, normalize, add128):
    """Перевод float-результата свёртки в градации серого (0..255).

    norm_sum — сумма всех коэффициентов матрицы.
    normalize=True  -> деление на norm_sum (если она не равна 0),
                       т.е. нормирование на масштабный коэффициент;
    add128=True     -> прибавление 128 перед обрезкой диапазона,
                       чтобы не терять отрицательные результаты
                       (как в примере оператора Собеля);
    в конце значение ограничивается функцией clamp.
    """
    h = len(vals)
    w = len(vals[0])
    out = [[0] * w for _ in range(h)]
    for y in range(h):
        orow = out[y]
        vrow = vals[y]
        for x in range(w):
            v = vrow[x]
            if normalize and norm_sum != 0:
                v /= norm_sum
            if add128:
                v += 128
            orow[x] = clamp(v)
    return out


# ------------------------------------------------------------
# Размытие (нужно для high-pass фильтра, п.1 задания)
# ------------------------------------------------------------

def convolve1d(gray, kernel, r, horizontal):
    """Одномерная свёртка float-матрицы с ядром kernel длины 2*r+1.

    horizontal=True  — проход вдоль строки (вклад соседей по x);
    horizontal=False — проход вдоль столбца (вклад соседей по y).
    За границей — дублирование крайнего пикселя.
    Ядро должно быть нормировано (сумма коэффициентов = 1).
    """
    h = len(gray)
    w = len(gray[0])
    if horizontal:
        out = [[0.0] * w for _ in range(h)]
        for y in range(h):
            row = gray[y]
            orow = out[y]
            for x in range(w):
                acc = 0.0
                for i in range(2 * r + 1):
                    xx = x + i - r
                    if xx < 0:
                        xx = 0
                    elif xx >= w:
                        xx = w - 1
                    acc += kernel[i] * row[xx]
                orow[x] = acc
        return out
    else:
        out = [[0.0] * w for _ in range(h)]
        for y in range(h):
            orow = out[y]
            yidx = [min(max(y + i - r, 0), h - 1) for i in range(2 * r + 1)]
            for x in range(w):
                acc = 0.0
                for i in range(2 * r + 1):
                    acc += kernel[i] * gray[yidx[i]][x]
                orow[x] = acc
        return out


def gaussian_kernel_1d(sigma):
    """Строит одномерное ядро Гаусса G(t)=exp(-t^2/(2*sigma^2)).

    Окно ядра — ±3*sigma (дальше вклад ядра пренебрежимо мал).
    Ядро нормируется так, чтобы сумма коэффициентов равнялась 1.
    Возвращает (kernel, radius).
    """
    sigma = max(0.1, float(sigma))
    r = max(1, int(3 * sigma + 0.5))
    kernel = [math.exp(-(i * i) / (2 * sigma * sigma)) for i in range(-r, r + 1)]
    s = sum(kernel)
    return [v / s for v in kernel], r


def blur_gray(gray, method, param):
    """Размывает градационное изображение одним из двух способов.

    method='box'  — усреднение по квадратному окну радиуса param
                    (ядро — одинаковые веса 1, сумма нормируется в 1);
    method='gauss'— гауссово размытие с СКО (сигмой) param.

    В обоих случаях применяется РАЗДЕЛИМАЯ свёртка: сначала проход
    по строкам, затем по столбцам, что в разы быстрее полного 2D.
    """
    if method == "gauss":
        kernel, r = gaussian_kernel_1d(param)
    else:
        r = max(1, int(param))
        kernel = [1.0 / (2 * r + 1)] * (2 * r + 1)
    tmp = convolve1d(gray, kernel, r, horizontal=True)
    return convolve1d(tmp, kernel, r, horizontal=False)


# ------------------------------------------------------------
# High-pass фильтр (п.1 задания)
# ------------------------------------------------------------

def highpass_gray(gray, blurred, c, shift):
    """High-pass фильтрация: ВЧ = ИСХ – РАЗМ*с.

    gray    — исходная яркость;
    blurred — размытая яркость (РЗАМ);
    c       — параметр усиления (обычно 1.0);
    shift   — если True, к разности прибавляется 128
              (середина диапазона), чтобы не потерять
              отрицательные значения; если False —
              отрицательные значения просто обрезаются до 0.
    """
    h = len(gray)
    w = len(gray[0])
    out = [[0] * w for _ in range(h)]
    off = 128 if shift else 0
    for y in range(h):
        orow = out[y]
        grow = gray[y]
        brow = blurred[y]
        for x in range(w):
            orow[x] = clamp(grow[x] - brow[x] * c + off)
    return out


# ------------------------------------------------------------
# Оператор Собеля — выделение границ (п.4 задания)
# ------------------------------------------------------------

# ядра Собеля по X и по Y (отвечают за горизонтальные и вертикальные перепады)
SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
SOBEL_Y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]


def sobel_edges(gray, thresh_frac):
    """Выделение границ оператором Собеля.

    1) Gx и Gy — свёртки изображения с матрицами SOBEL_X и SOBEL_Y
       (считаются в float, без обрезки диапазона).
    2) Модуль градиента G = sqrt(Gx^2 + Gy^2) — «сила края».
       Значения Собеля завышены примерно в 4 раза, поэтому
       делим на 4, чтобы уместить в 0..255.
    3) Пиксели со значением меньше thresh_frac * max(G)
       считаются фоном и обнуляются — так убирается шум.
    """
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    h = len(gray)
    w = len(gray[0])

    mag = [[0.0] * w for _ in range(h)]
    maxv = 0.0
    for y in range(h):
        mrow = mag[y]
        xrow = gx[y]
        yrow = gy[y]
        for x in range(w):
            v = math.hypot(xrow[x], yrow[x]) / 4.0
            mrow[x] = v
            if v > maxv:
                maxv = v

    thresh = thresh_frac * maxv
    out = [[0] * w for _ in range(h)]
    for y in range(h):
        orow = out[y]
        mrow = mag[y]
        for x in range(w):
            orow[x] = clamp(mrow[x]) if mrow[x] >= thresh else 0
    return out


# ------------------------------------------------------------
# Детектор углов Харриса (п.3 задания)
# ------------------------------------------------------------

def smooth_float(vals, radius):
    """Усреднение float-матрицы окном (2*radius+1)^2.

    Делает две разделимые 1D-свёртки (по строкам и столбцам)
    с ядром из одинаковых весов — это «box blur» для float-данных.
    """
    n = 2 * radius + 1
    kernel = [1.0 / n] * n
    tmp = convolve1d(vals, kernel, radius, horizontal=True)
    return convolve1d(tmp, kernel, radius, horizontal=False)


def harris_corners(gray, thresh_frac, win=3):
    """Поиск углов методом Харриса.

    Идея: в углу яркость меняется сразу в двух направлениях,
    поэтому локальные градиенты Ix и Iy велики и не коррелированы.

    1) Ix, Iy — градиенты изображения (свёртки с ядрами Собеля).
    2) Структурный тензор M = [[A,B],[B,C]], где
       A=сгл(Ix^2), C=сгл(Iy^2), B=сгл(Ix*Iy), «сгл» — сглаживание
       окном win*win (по умолчанию 3*3).
    3) Отклик R = det(M) - k*(trace M)^2, k=0.04.
       Уголам соответствуют большие положительные R.
    4) Пиксель помечается белым, если R > thresh_frac * max(R).
    """
    k_harris = 0.04
    ix = convolve2d(gray, SOBEL_X)
    iy = convolve2d(gray, SOBEL_Y)

    h = len(gray)
    w = len(gray[0])
    ixx = [[ix[y][x] * ix[y][x] for x in range(w)] for y in range(h)]
    iyy = [[iy[y][x] * iy[y][x] for x in range(w)] for y in range(h)]
    ixy = [[ix[y][x] * iy[y][x] for x in range(w)] for y in range(h)]

    # сглаживаем компоненты тензора, чтобы оценка была устойчивой к шуму
    radius = max(1, win // 2)
    a = smooth_float(ixx, radius)
    b = smooth_float(ixy, radius)
    c = smooth_float(iyy, radius)

    resp = [[0.0] * w for _ in range(h)]
    maxr = 0.0
    for y in range(h):
        rrow = resp[y]
        ay = a[y]
        by = b[y]
        cy = c[y]
        for x in range(w):
            av = ay[x]
            bv = by[x]
            cv = cy[x]
            det = av * cv - bv * bv
            tr = av + cv
            r = det - k_harris * tr * tr
            rrow[x] = r
            if r > maxr:
                maxr = r

    thresh = thresh_frac * maxr
    out = [[0] * w for _ in range(h)]
    for y in range(h):
        orow = out[y]
        rrow = resp[y]
        for x in range(w):
            if rrow[x] > thresh:
                orow[x] = 255
    return out


# ------------------------------------------------------------
# Стандартные матрицы для свёртки (п.2.1 задания)
# ------------------------------------------------------------

MATRICES = {
    "Тождественная 1*1": [[1]],
    "Размытие 3*3": [[1, 1, 1], [1, 1, 1], [1, 1, 1]],
    "Размытие 5*5": [[1] * 5 for _ in range(5)],
    "Резкость": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
    "Собель по X": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    "Собель по Y": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
    "Лаплас": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
    "Тиснение": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
}


def parse_matrix(text):
    """Разбирает строку с коэффициентами матрицы.

    Числа могут разделяться пробелами, запятыми, точками с запятой
    или переводами строк — всё это единый ввод n² элементов.
    Количество элементов должно быть полным квадратом n².
    Возвращает матрицу n*n из float. При ошибке — ValueError.
    """
    toks = [t for t in re.split(r"[\s,;]+", text.strip()) if t]
    vals = []
    for t in toks:
        try:
            vals.append(float(t))
        except ValueError:
            raise ValueError(f"не число: «{t}»")
    total = len(vals)
    n = math.isqrt(total)
    if n * n != total or n < 1:
        raise ValueError(
            f"элементов: {total}, а нужно квадрат числа (1, 4, 9, 16, ...)"
        )
    return [vals[i * n:(i + 1) * n] for i in range(n)]


def matrix_to_text(kernel):
    """Превращает матрицу в строку чисел через пробел — для поля ввода."""
    return " ".join(str(int(v) if v == int(v) else v) for row in kernel for v in row)


class ImageLabApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Задание 4")
        self.original_pixels = None
        self.current_pixels = None
        self.img_w = 0
        self.img_h = 0
        self.orig_w = 0
        self.orig_h = 0
        self.zoom = 1.0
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

        # кнопки масштаба поверх окна изображения (слева снизу).
        # place() привязывает панель к самому холсту, поэтому она
        # не прокручивается вместе с изображением.
        self.zoom_bar = tk.Frame(self.canvas, bg="white")
        tk.Button(
            self.zoom_bar, text="+", width=3, command=lambda: self.zoom_image(1.25)
        ).pack(side="left", padx=2, pady=2)
        tk.Button(
            self.zoom_bar, text="−", width=3, command=lambda: self.zoom_image(0.8)
        ).pack(side="left", padx=2, pady=2)
        self.zoom_bar.place(
            in_=self.canvas, relx=0.0, rely=1.0, anchor="sw", x=8, y=-8
        )

        # правая панель с вкладками «Задание 2» и «Задание 4»
        panel = tk.Frame(self.root, padx=5, pady=5)
        panel.grid(row=0, column=1, sticky="nsew")
        panel.rowconfigure(0, weight=1)
        panel.columnconfigure(0, weight=1)

        nb = ttk.Notebook(panel)
        nb.grid(row=0, column=0, sticky="nsew")

        tab2 = tk.Frame(nb, padx=4, pady=4)
        tab4 = tk.Frame(nb, padx=4, pady=4)
        nb.add(tab2, text="Задание 2")
        nb.add(tab4, text="Задание 4")

        self._build_tab2(tab2)
        self._build_tab4(tab4)

    # содержимое вкладки «Задание 2» — методы второй лабораторной
    def _build_tab2(self, tab):
        tab.columnconfigure(0, weight=1, uniform="col")
        tab.columnconfigure(1, weight=1, uniform="col")

        # верхние одиночные кнопки (2 столбца)
        top_buttons = [
            ("1) Загрузить изображение", self.load_image),
            ("2) Ч/б, каналы и гистограммы", self.show_channels),
            ("8) Сохранить текущее", self.save_image),
            ("6) Профиль строки (исходное)", self.show_row_profile),
            ("Сбросить к исходному", self.reset_image),
            ("7) Карта контрастности", self.show_contrast_map),
        ]
        for i, (text, cmd) in enumerate(top_buttons):
            tk.Button(tab, text=text, command=cmd).grid(
                row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2
            )

        row = (len(top_buttons) + 1) // 2  # начинаем ниже кнопок

        # статистика на всю ширину
        tk.Label(tab, text="3) Статистика под курсором:", anchor="w").grid(
            row=row, column=0, columnspan=2, sticky="ew", pady=(10, 0)
        )
        row += 1
        tk.Label(
            tab,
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

        f1 = tk.LabelFrame(tab, text="5.a) Яркость: глобально / каналы")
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

        f2 = tk.LabelFrame(tab, text="5.b) Контрастность")
        tk.Button(
            f2, text="Повысить (*1.2)", command=lambda: self.adjust_contrast(1.2)
        ).pack(fill="x")
        tk.Button(
            f2, text="Понизить (*0.8)", command=lambda: self.adjust_contrast(0.8)
        ).pack(fill="x")
        groups.append(f2)

        f3 = tk.LabelFrame(tab, text="5.c) Негатив")
        tk.Button(f3, text="Негатив всего", command=self.negative_all).pack(fill="x")
        for name, idx in [("R", 0), ("G", 1), ("B", 2)]:
            tk.Button(
                f3,
                text=f"Негатив {name}",
                command=lambda i=idx: self.negative_channel(i),
            ).pack(fill="x")
        groups.append(f3)

        f4 = tk.LabelFrame(tab, text="5.d) Обмен каналов")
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

        f5 = tk.LabelFrame(tab, text="5.e) Отражение")
        tk.Button(f5, text="По горизонтали", command=self.mirror_horizontal).pack(
            fill="x"
        )
        tk.Button(f5, text="По вертикали", command=self.mirror_vertical).pack(fill="x")
        groups.append(f5)

        f6 = tk.LabelFrame(tab, text="5.f) Удаление шума (размытие)")
        tk.Button(f6, text="4-связность", command=lambda: self.blur(4)).pack(fill="x")
        tk.Button(f6, text="8-связность", command=lambda: self.blur(8)).pack(fill="x")
        groups.append(f6)

        f7 = tk.LabelFrame(tab, text="5.g) Гамма-коррекция")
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

    def _build_tab4(self, tab):
        tk.Label(
            tab,
            text="Фильтры считаются по яркости и показывают результат в новом окне.",
            fg="gray",
            wraplength=230,
            justify="left",
        ).pack(anchor="w", pady=(0, 6))

        # общие кнопки, продублированные для удобства
        common = [
            ("Загрузить изображение", self.load_image),
            ("Сохранить текущее", self.save_image),
            ("Сбросить к исходному", self.reset_image),
        ]
        for text, cmd in common:
            tk.Button(tab, text=text, command=cmd).pack(fill="x", pady=2)

        tk.Label(tab, text="Задание 4:", font=("TkDefaultFont", 9, "bold")).pack(
            anchor="w", pady=(10, 2)
        )
        feat_buttons = [
            ("1) High-pass фильтр", self.highpass_dialog),
            ("2) Свёртка с матрицей", self.convolution_dialog),
            ("3) Углы (Харрис)", self.harris_dialog),
            ("4) Границы (Собель)", self.sobel_dialog),
        ]
        for text, cmd in feat_buttons:
            tk.Button(tab, text=text, command=cmd).pack(fill="x", pady=2)

    # ================================================================
    # Функции из второй лабораторной работы
    # ================================================================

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
        self.orig_w, self.orig_h = img.size
        self.zoom = 1.0
        self.original_pixels = pil_to_pixels(img)
        self.current_pixels = copy.deepcopy(self.original_pixels)
        self.display_current()

    # сбросить изображение
    def reset_image(self):
        if self.original_pixels is None:
            return
        self.zoom = 1.0
        self.current_pixels = copy.deepcopy(self.original_pixels)
        self.display_current()

    # заголовок окна
    def update_title(self):
        if not self.img_w or not self.img_h:
            self.root.title("Задание 4")
            return
        text = f"{self.img_w}*{self.img_h}"
        if (self.img_w, self.img_h) != (self.orig_w, self.orig_h):
            text += f" (исходное {self.orig_w}*{self.orig_h})"
        text += f" | масштаб *{self.zoom:.4g}"
        self.root.title(f"Задание 4 - {text}")

    def zoom_image(self, factor):
        if self.current_pixels is None:
            return
        pil = pixels_to_pil(self.current_pixels)
        nw = max(1, int(round(pil.width * factor)))
        nh = max(1, int(round(pil.height * factor)))
        if (nw, nh) == (pil.width, pil.height):
            return
        # ресемплируется через PIL.resize с интерполяцией LANCZOS (сглаживание)
        pil = pil.resize((nw, nh), Image.LANCZOS)
        self.img_w, self.img_h = nw, nh
        self.current_pixels = pil_to_pixels(pil)
        self.zoom *= factor
        self.display_current()

    # перерисовка
    def display_current(self):
        if self.current_pixels is None:
            return
        pil = pixels_to_pil(self.current_pixels)
        self.photo = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.config(scrollregion=(0, 0, pil.width, pil.height))
        self.rect_id = None
        self.update_title()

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

    # 2 def) изображение в отдельном окне
    def show_image_window(self, title, pixels, channel_idx=None):
        top = tk.Toplevel(self.root)
        top.title(title)

        # исходный "цветной" вариант канала - сохраняем для переключения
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

    # 2 def) гистограмма яркости в отдельном окне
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
    def on_motion(self, event):
        if self.current_pixels is None:
            return

        x = int(self.canvas.canvasx(event.x))
        y = int(self.canvas.canvasy(event.y))

        if 0 <= x < self.img_w and 0 <= y < self.img_h:
            r, g, b = self.current_pixels[y][x]
            # c) интенсивность [R(p) + G(p) + В(р)]/3 в точке р;
            intensity = (r + g + b) // 3

            vals = []  # для вычисления среднего и стандартного отклонения
            for dy in range(-5, 6):
                for dx in range(-5, 6):
                    xx = min(
                        max(x + dx, 0), self.img_w - 1
                    )  # ограничение по горизонтали (чтобы не выбрать несуществующие пиксели)
                    yy = min(max(y + dy, 0), self.img_h - 1)
                    q = self.current_pixels[yy][xx]  # выбор пикселя
                    vals.append((q[0] + q[1] + q[2]) // 3)  # яркость

            # d) среднее 𝜇𝑊𝑝 и стандартное отклонение 𝑠𝑊𝑝;
            mean = sum(vals) / len(vals)  # среднее
            variance = sum((v - mean) ** 2 for v in vals) / len(
                vals
            )  # дисперсия - это мера разброса данных относительно их среднего значения
            std = math.sqrt(variance)  # среднеквадратичное отклонение (стандартное)

            self.stats_var.set(
                f"x={x}, y={y}\n"
                f"RGB=({r}, {g}, {b})\n"
                f"I = (R+G+B)/3 = {intensity}\n"
                f"μ по окну 11*11 = {mean:.2f}\n"
                f"σ^2 по окну 11*11 = {variance:.2f}\n"
                f"σ по окну 11*11 = {std:.2f}"
            )

            if self.rect_id:
                self.canvas.delete(self.rect_id)
            # a) внешняя рамка 13*13 вокруг окна 11*11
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

    # ================================================================
    # Вспомогательные методы для запуска тяжёлых вычислений
    # ================================================================

    # Тяжёлые фильтры считаются в отдельном потоке, чтобы окно
    # не "зависало". func() выполняется в потоке и возвращает
    # градационное изображение (список списков int), а on_done
    # вызывается в главном потоке с этим результатом.
    def run_in_thread(self, func, on_done):
        self.root.config(cursor="watch")

        def worker():
            try:
                result = func()
                err = None
            except Exception as e:  # ошибка должна показаться пользователю
                result, err = None, e
            self.root.after(0, lambda: self.on_thread_done(result, err, on_done))

        threading.Thread(target=worker, daemon=True).start()

    def on_thread_done(self, result, err, on_done):
        self.root.config(cursor="")
        if err is not None:
            messagebox.showerror("Ошибка вычисления", str(err))
            return
        on_done(result)

    def show_gray_result(self, title, gray):
        """Показывает градационный результат в отдельном окне."""
        self.show_image_window(title, gray_to_rgb(gray))

    # ================================================================
    # Задание 4, п.1 — High-pass фильтр
    # ================================================================

    def highpass_dialog(self):
        """Окно настройки high-pass фильтра.

        Пользователь выбирает способ размытия (усреднение по квадратному
        окну или гауссово), параметр c и способ обработки отрицательных
        значений (сдвиг +128 или обрезка до 0).
        """
        if self.current_pixels is None:
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение.")
            return

        top = tk.Toplevel(self.root)
        top.title("1) High-pass фильтр")

        tk.Label(top, text="Способ размытия:").pack(anchor="w")
        method_var = tk.StringVar(value="box")
        tk.Radiobutton(
            top,
            text="Усреднение (квадратное окно)",
            variable=method_var,
            value="box",
        ).pack(anchor="w")
        tk.Radiobutton(
            top, text="Гауссово размытие", variable=method_var, value="gauss"
        ).pack(anchor="w")

        fr = tk.Frame(top)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="Радиус окна:").pack(side="left")
        radius_var = tk.StringVar(value="2")
        tk.Entry(fr, textvariable=radius_var, width=6).pack(side="left", padx=4)
        tk.Label(fr, text="σ гауссиана:").pack(side="left", padx=(10, 0))
        sigma_var = tk.StringVar(value="1.0")
        tk.Entry(fr, textvariable=sigma_var, width=6).pack(side="left", padx=4)

        fr = tk.Frame(top)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="Параметр c:").pack(side="left")
        c_var = tk.StringVar(value="1.0")
        tk.Entry(fr, textvariable=c_var, width=8).pack(side="left", padx=4)

        tk.Label(top, text="Отрицательная яркость:").pack(anchor="w")
        neg_var = tk.StringVar(value="shift")
        tk.Radiobutton(
            top,
            text="Сдвиг +128 (не терять отрицательные)",
            variable=neg_var,
            value="shift",
        ).pack(anchor="w")
        tk.Radiobutton(
            top,
            text="Обрезать до 0",
            variable=neg_var,
            value="clamp",
        ).pack(anchor="w")

        def compute():
            try:
                method = method_var.get()
                param = (
                    float(sigma_var.get()) if method == "gauss" else float(radius_var.get())
                )
                c = float(c_var.get())
            except ValueError:
                messagebox.showerror("Ошибка", "Параметры должны быть числами.")
                return

            gray = rgb_to_gray(self.current_pixels)

            def job():
                # 1) размытое изображение РАЗМ выбранным способом
                blurred = blur_gray(gray, method, param)
                # 2) ВЧ = ИСХ - РАЗМ*c
                return highpass_gray(gray, blurred, c, neg_var.get() == "shift")

            label = "усреднение" if method == "box" else "гаусс"
            self.run_in_thread(
                job,
                lambda g: self.show_gray_result(f"High-pass ({label}, c={c})", g),
            )

        tk.Button(top, text="Построить", command=compute).pack(pady=6)

    # ================================================================
    # Задание 4, п.2 — свёртка с произвольной матрицей
    # ================================================================

    def convolution_dialog(self):
        """Окно настройки свёртки.

        Можно выбрать стандартную матрицу из списка или ввести
        свою — все коэффициенты n² записываются в одно поле через
        пробел или запятую. Галочка «Нормализация» включает деление
        на сумму коэффициентов, галочка «+128» прибавляет 128 к
        результату перед обрезкой диапазона.
        """
        if self.current_pixels is None:
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение.")
            return

        top = tk.Toplevel(self.root)
        top.title("2) Свёртка с матрицей")

        tk.Label(top, text="Стандартные матрицы:").pack(anchor="w")
        names = list(MATRICES.keys())
        listbox = tk.Listbox(top, height=6, width=32)
        for name in names:
            listbox.insert(tk.END, name)
        listbox.pack(anchor="w")
        listbox.selection_set(0)

        matrix_var = tk.StringVar(value=matrix_to_text(MATRICES[names[0]]))

        def on_select(_event=None):
            sel = listbox.curselection()
            if sel:
                matrix_var.set(matrix_to_text(MATRICES[names[sel[0]]]))

        listbox.bind("<<ListboxSelect>>", on_select)

        tk.Label(top, text="Матрица n*n (числа через пробел/запятую):").pack(
            anchor="w", pady=(6, 0)
        )
        tk.Entry(top, textvariable=matrix_var, width=48).pack(anchor="w")

        norm_var = tk.BooleanVar(value=False)
        add128_var = tk.BooleanVar(value=False)
        tk.Checkbutton(
            top,
            text="Нормализация (деление на сумму коэффициентов)",
            variable=norm_var,
        ).pack(anchor="w")
        tk.Checkbutton(
            top,
            text="+128 (сохранить отрицательные значения)",
            variable=add128_var,
        ).pack(anchor="w")

        def compute():
            try:
                kernel = parse_matrix(matrix_var.get())
            except ValueError as e:
                messagebox.showerror("Ошибка матрицы", str(e))
                return

            norm_sum = sum(v for row in kernel for v in row)
            normalize = norm_var.get()
            add128 = add128_var.get()
            n = len(kernel)
            gray = rgb_to_gray(self.current_pixels)

            def job():
                raw = convolve2d(gray, kernel)  # float-результат без обрезки
                return float_result_to_gray(raw, norm_sum, normalize, add128)

            sel = listbox.curselection()
            mname = names[sel[0]] if sel else f"{n}*{n}"
            opts = []
            if normalize:
                opts.append("норм")
            if add128:
                opts.append("+128")
            suffix = f" ({', '.join(opts)})" if opts else ""
            self.run_in_thread(
                job, lambda g: self.show_gray_result(f"Свёртка: {mname}{suffix}", g)
            )

        tk.Button(top, text="Применить", command=compute).pack(pady=6)

    # ================================================================
    # Задание 4, п.3 — углы (метод Харриса)
    # ================================================================

    def harris_dialog(self):
        """Окно настройки детектора углов Харриса.

        Пользователь задаёт порог (в процентах от максимального
        отклика R) и окно сглаживания структурного тензора.
        """
        if self.current_pixels is None:
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение.")
            return

        top = tk.Toplevel(self.root)
        top.title("3) Углы (Харрис)")

        fr = tk.Frame(top)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="Порог, % от max R:").pack(side="left")
        thr_var = tk.StringVar(value="1.0")
        tk.Entry(fr, textvariable=thr_var, width=8).pack(side="left", padx=4)

        fr = tk.Frame(top)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="Окно сглаживания (нечётное):").pack(side="left")
        win_var = tk.StringVar(value="3")
        tk.Entry(fr, textvariable=win_var, width=6).pack(side="left", padx=4)

        tk.Label(
            top,
            text="Белые точки — обнаруженные углы (чёрный фон).",
            fg="gray",
        ).pack(anchor="w", pady=4)

        def compute():
            try:
                thr_frac = float(thr_var.get()) / 100.0
                win = int(win_var.get())
                if win < 1:
                    win = 1
                if win % 2 == 0:
                    win += 1
            except ValueError:
                messagebox.showerror("Ошибка", "Параметры должны быть числами.")
                return

            gray = rgb_to_gray(self.current_pixels)

            def job():
                return harris_corners(gray, thr_frac, win=win)

            self.run_in_thread(
                job, lambda g: self.show_gray_result(f"Углы (Харрис, {thr_frac*100:.1f}%)", g)
            )

        tk.Button(top, text="Построить", command=compute).pack(pady=6)

    # ================================================================
    # Задание 4, п.4 — границы (оператор Собеля)
    # ================================================================

    def sobel_dialog(self):
        """Окно настройки выделения границ оператором Собеля.

        Порог задаётся в процентах от максимального значения
        градиента: всё, что слабее, считается фоном.
        """
        if self.current_pixels is None:
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение.")
            return

        top = tk.Toplevel(self.root)
        top.title("4) Границы (Собель)")

        fr = tk.Frame(top)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="Порог, % от max градиента:").pack(side="left")
        thr_var = tk.StringVar(value="10.0")
        tk.Entry(fr, textvariable=thr_var, width=8).pack(side="left", padx=4)

        tk.Label(
            top,
            text="Яркие линии — границы объектов на чёрном фоне.",
            fg="gray",
        ).pack(anchor="w", pady=4)

        def compute():
            try:
                thr_frac = float(thr_var.get()) / 100.0
            except ValueError:
                messagebox.showerror("Ошибка", "Порог должен быть числом.")
                return

            gray = rgb_to_gray(self.current_pixels)

            def job():
                return sobel_edges(gray, thr_frac)

            self.run_in_thread(
                job, lambda g: self.show_gray_result(f"Границы (Собель, {thr_frac*100:.0f}%)", g)
            )

        tk.Button(top, text="Построить", command=compute).pack(pady=6)


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageLabApp(root)
    root.mainloop()
