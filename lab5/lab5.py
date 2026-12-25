import copy
import math
import threading
import tkinter as tk
from collections.abc import Sequence
from tkinter import filedialog, messagebox, ttk

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray
from PIL import Image, ImageTk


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


# перевод RGB-изображения в градации серого
def rgb_to_gray(pixels):
    """Интенсивность каждого пикселя - среднее арифметическое каналов R, G, B."""
    return [[(r + g + b) // 3 for (r, g, b) in row] for row in pixels]


# перевод градаций серого в RGB (одинаковые каналы)
def gray_to_rgb(gray):
    """Каждое значение яркости v превращается в пиксель (v, v, v)."""
    return [[(v, v, v) for v in row] for row in gray]


def convolve2d(gray, kernel):
    """Свёртка ЧБ изображения с матрицей весов (список списков float).

    За границей - дублирование крайнего пикселя.
    Возвращает матрицу float БЕЗ обрезки диапазона.
    """
    h = len(gray)
    w = len(gray[0])
    n = len(kernel)
    r = n // 2

    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        orow = out[y]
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


def convolve1d(gray, kernel, r, horizontal):
    """Одномерная свёртка float-матрицы с ядром kernel длины 2*r+1.

    horizontal=True - проход вдоль строки; False - вдоль столбца.
    За границей - дублирование крайнего пикселя.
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
    """Одномерное ядро Гаусса G(t)=exp(-t^2/(2*sigma^2)), окно ±3*sigma.

    Ядро нормируется так, чтобы сумма коэффициентов равнялась 1.
    Возвращает (kernel, radius).
    """
    sigma = max(0.1, float(sigma))
    r = max(1, int(3 * sigma + 0.5))
    kernel = [math.exp(-(i * i) / (2 * sigma * sigma)) for i in range(-r, r + 1)]
    s = sum(kernel)
    return [v / s for v in kernel], r


def blur_gray(gray, method, param):
    """Размытие градационного изображения.

    method='box' - усреднение по квадратному окну радиуса param;
    method='gauss'- гауссово размытие с СКО (сигмой) param.

    Применяется разделимая свёртка: сначала по строкам, затем по столбцам.
    """
    if method == "gauss":
        kernel, r = gaussian_kernel_1d(param)
    else:
        r = max(1, int(param))
        kernel = [1.0 / (2 * r + 1)] * (2 * r + 1)
    tmp = convolve1d(gray, kernel, r, horizontal=True)
    return convolve1d(tmp, kernel, r, horizontal=False)


# ядра Собеля
SOBEL_X = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
SOBEL_Y = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]


# Возвращает матрицу float-значений «силы края» и её максимум (для задания порога в процентах).
def sobel_magnitude(gray) -> tuple[list[list[float]], float]:
    """Модуль градиента Собеля G = sqrt(Gx^2 + Gy^2).

    Возвращает (magnitude, max_value): матрицу float-значений «силы края»
    и её максимум (для задания порога в процентах).
    """
    gx = convolve2d(gray, SOBEL_X)
    gy = convolve2d(gray, SOBEL_Y)
    h = len(gray)
    w = len(gray[0])

    magnitude = [[0.0] * w for _ in range(h)]
    maxv = 0.0
    for y in range(h):
        mrow = magnitude[y]
        xrow = gx[y]
        yrow = gy[y]
        for x in range(w):
            v = math.hypot(xrow[x], yrow[x]) / 4.0
            mrow[x] = v
            maxv = max(maxv, v)
    return magnitude, maxv


def binarize(matrix, threshold):
    """Бинаризация матрицы: 255, где значение >= threshold, иначе 0."""
    h = len(matrix)
    w = len(matrix[0])
    out = [[0] * w for _ in range(h)]
    for y in range(h):
        orow = out[y]
        mrow = matrix[y]
        for x in range(w):
            orow[x] = 255 if mrow[x] >= threshold else 0
    return out


# Задание 1: сегментация через поиск неоднородностей
def sobel_edges(gray, thresh_frac):
    """Карта границ по модулю градиента Собеля.

    Пиксели со значением градиента меньше thresh_frac * max(G)
    считаются однородными участками и обнуляются - остаются только
    границы неоднородностей (сегменты отделены друг от друга).
    """
    magnitude, maxv = sobel_magnitude(gray)
    return binarize(magnitude, thresh_frac * maxv)


def canny_edges(gray, sigma, low_frac, high_frac):
    """Выделение краёв алгоритмом Кэнни.

    1) Гауссово размытие (подавление шума) с параметром sigma.
    2) Градиент Собеля -> модуль и направление.
    3) Нежёсткий максимум (NMS - non-maximum suppression): точка остаётся, только если её
    модуль градиента больше соседей вдоль направления градиента
    (направление квантуется до 0/45/90/135 градусов).
    4) Гистерезис: пиксели с модулем >= high_frac*max - сильные края;
    от них по 8-связности подтягиваются пиксели >= low_frac*max -
    слабые края, связанные с сильными.
    """
    blurred = blur_gray(gray, "gauss", sigma)
    gx = convolve2d(blurred, SOBEL_X)
    gy = convolve2d(blurred, SOBEL_Y)
    h = len(gray)
    w = len(gray[0])

    # модуль и сектор направления градиента для каждого пикселя
    magnitude = [[0.0] * w for _ in range(h)]
    sector = [[0] * w for _ in range(h)]
    maxv = 0.0
    for y in range(h):
        mrow = magnitude[y]
        srow = sector[y]
        xrow = gx[y]
        yrow = gy[y]
        for x in range(w):
            vx = xrow[x]
            vy = yrow[x]
            v = math.hypot(vx, vy)
            mrow[x] = v
            maxv = max(maxv, v)
            # угол градиента -> сектор 0/1/2/3 (0,45,90,135 градусов)
            ang = math.atan2(vy, vx)
            srow[x] = int(((ang + math.pi / 8) % (math.pi)) // (math.pi / 4)) % 4

    # NMS: сравнение с двумя соседями вдоль направления градиента
    # sector 0 -> горизонталь (E/W), 1 -> диагональ \ (NW/SE),
    # sector 2 -> вертикаль (N/S), 3 -> диагональ / (NE/SW)
    offsets = [((1, 0), (-1, 0)), ((1, 1), (-1, -1)), ((0, 1), (0, -1)), ((1, -1), (-1, 1))]
    nms = [[False] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            if magnitude[y][x] <= 0:
                continue
            (d1x, d1y), (d2x, d2y) = offsets[sector[y][x]]
            x1 = min(max(x + d1x, 0), w - 1)
            y1 = min(max(y + d1y, 0), h - 1)
            x2 = min(max(x + d2x, 0), w - 1)
            y2 = min(max(y + d2y, 0), h - 1)
            v = magnitude[y][x]
            if v >= magnitude[y1][x1] and v >= magnitude[y2][x2]:
                nms[y][x] = True

    low = low_frac * maxv
    high = high_frac * maxv
    strong = [[False] * w for _ in range(h)]
    weak = [[False] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            if not nms[y][x]:
                continue
            v = magnitude[y][x]
            if v >= high:
                strong[y][x] = True
            elif v >= low:
                weak[y][x] = True

    # гистерезис: от сильных краёв по 8-связности собираем слабые
    out = [[0] * w for _ in range(h)]
    stack = []
    for y in range(h):
        for x in range(w):
            if strong[y][x]:
                out[y][x] = 255
                stack.append((x, y))
    while stack:
        x, y = stack.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                xx = x + dx
                yy = y + dy
                if (0 > xx or xx >= w) or (0 > yy or yy >= h) or out[yy][xx] != 0 or not strong[yy][xx] and not weak[yy][xx]:
                    continue
                out[yy][xx] = 255
                stack.append((xx, yy))
    return out


# Задание 2: сегментация с глобальным порогом
def image_histogram(gray):
    """Гистограмма яркости: hist[v] - число пикселей со значением v."""
    hist = [0] * 256
    for row in gray:
        for v in row:
            hist[v] += 1
    return hist


def smooth_histogram(hist, passes):
    """Сглаживание гистограммы ядром [0.25, 0.5, 0.25].

    passes - число проходов сглаживания. Края обрезаются
    дублированием крайнего значения. Сумма гистограммы
    (площадь) при этом сохраняется.
    """
    cur = [float(v) for v in hist]
    for _ in range(max(0, int(passes))):
        nxt = [0.0] * 256
        for i in range(256):
            l = cur[i - 1] if i > 0 else cur[i]
            r = cur[i + 1] if i < 255 else cur[i]
            nxt[i] = 0.25 * l + 0.5 * cur[i] + 0.25 * r
        cur = nxt
    return cur


def find_peaks(hist):
    """Поиск пиков (локальных максимумов) на гистограмме.

    Пик - точка, большая обоих соседей; слишком низкие пики
    (меньше 1% от максимума) отбрасываются как шум.
    Возвращает список позиций, отсортированный по высоте (сначала выше).
    """
    maxh = max(hist) if hist else 0
    if maxh <= 0:
        return []
    min_h = 0.01 * maxh
    peaks = []
    for i in range(1, 255):
        if hist[i] > hist[i - 1] and hist[i] >= hist[i + 1] and hist[i] >= min_h:
            peaks.append(i)
    peaks.sort(key=lambda index: hist[index], reverse=True)
    return peaks


def ptile_threshold(hist, p):
    """P-tile: порог, ниже которого лежит доля p% всех пикселей.

    Идём по гистограмме слева направо, пока накопленная
    площадь не достигнет p% от общей - позиция и есть порог.
    """
    total = sum(hist)
    if total <= 0:
        return 127.5
    target = total * p / 100.0
    acc = 0.0
    for i, c in enumerate(hist):
        acc += c
        if acc >= target:
            # линейная интерполяция внутри бина для точности
            prev = acc - c
            frac = (target - prev) / c if c > 0 else 0.0
            return i - 1 + min(max(frac, 0.0), 1.0)
    return 255.0


def iterative_threshold(hist, init=None):
    """Метод последовательных приближений.
    Стартовое T0 - либо середина между двумя главными пиками
    (init - их позиции), либо средняя яркость изображения.
    На каждом шаге пиксели делятся порогом на «тёмный» и «светлый»
    классы, t_new = (mean_dark + mean_light) / 2. Итерации
    продолжаются до сходимости (|dT| < 0.01) или 100 шагов.
    Все средние считаются по гистограмме (быстро и точно).
    """
    weights = [float(v) for v in hist]
    total = sum(weights)
    if total <= 0:
        return 127.5

    # начальное значение
    if init is not None:
        T = init # T - это порог, который мы ищем
    else:
        T = sum(i * w for i, w in enumerate(weights)) / total

    for _ in range(100):
        w0 = w1 = 0.0
        s0 = s1 = 0.0
        for i, w in enumerate(weights):
            if i < T:
                w0 += w
                s0 += i * w
            else:
                w1 += w
                s1 += i * w
        if w0 <= 0 or w1 <= 0:
            break
        m0 = s0 / w0
        m1 = s1 / w1
        t_new = (m0 + m1) / 2.0
        if abs(t_new - T) < 0.01:
            T = t_new
            break
        T = t_new
    return T


def select_diverse_peaks(peaks, k, min_dist=8):
    """Отбирает до k пиков с минимальным разделением min_dist бинов.
    Пики идут по убыванию высоты; пик отбрасывается, если он ближе
    min_dist к уже выбранному - иначе соседние вершины одного и того
    же модального распределения дадут почти одинаковые центры.
    """
    chosen = [] # Выбранные
    for p in peaks:
        if all(abs(p - c) >= min_dist for c in chosen):
            chosen.append(p)
            if len(chosen) >= k:
                break
    return chosen


def kmeans_histogram(hist: Sequence[float | int], k: int, peaks=None):
    """k-средних по гистограмме яркости (взвешенный Lloyd).

    Кластеры - центры серого. Гистограмма из 256 бинов служит
    взвешенной выборкой, поэтому k-means сводится к 256 точкам.

    Инициализация центров: если заданы peaks (позиции пиков
    сглаженной гистограммы) - берутся k самых высоких; иначе
    центры расставляются по квантилям. Пустой кластер
    переинициализируется в самый «тяжёлый» бин.
    Возвращает отсортированный список центров.
    """
    k = max(2, int(k))
    weights: NDArray[np.float64] = np.array(hist, dtype=np.float64)
    total = weights.sum()
    bins = np.arange(256, dtype=np.float64)
    if total <= 0:
        return [i * 255.0 / (k - 1) for i in range(k)]

    # выбор начальных центров
    centers = []
    if peaks:
        for p in select_diverse_peaks(peaks, k):
            centers.append(float(p))
    if len(centers) < k:
        # добираем квантилями
        cdf = np.cumsum(weights) / total # это функция делает кумулятивную сумму весов, это сумма вероятностей
        for i in range(k):
            if len(centers) >= k:
                break
            q = (i + 0.5) / k
            centers.append(float(bins[np.searchsorted(cdf, q)])) # эта функция находит индекс бина, где кумулятивная сумма весов больше q
    centers = np.array(sorted(set(centers)), dtype=np.float64)
    while len(centers) < k:  # на случай совпавших пиков
        centers = np.append(centers, centers[-1] + 1.0 if len(centers) else 0.0)
    centers = centers[:k]

    for _ in range(100):
        # присваивание бинов ближайшему центру
        d = np.abs(bins[:, None] - centers[None, :])
        assign = d.argmin(axis=1)
        new_centers = centers.copy()
        for j in range(k):
            mask = assign == j
            wsum = weights[mask].sum()
            if wsum > 0:
                new_centers[j] = (weights[mask] * bins[mask]).sum() / wsum
            else:
                # пустой кластер -> самый населённый бин подальше от центров
                far = int(np.argmax(weights * (d.min(axis=1))))
                new_centers[j] = float(far)
        if np.allclose(new_centers, centers, atol=0.01):
            centers = new_centers
            break
        centers = new_centers

    return sorted(float(c) for c in centers)


def segment_threshold(gray, T):
    """Бинарная сегментация по глобальному порогу: 255 если v >= T."""
    return binarize(gray, T)


def segment_kmeans(gray, centers):
    """Сегментация на k уровней: каждый пиксель заменяется
    центром ближайшего кластера (k-means по яркости)."""
    h = len(gray)
    w = len(gray[0])
    out = [[0] * w for _ in range(h)]
    for y in range(h):
        orow = out[y]
        grow = gray[y]
        for x in range(w):
            v = grow[x]
            best = centers[0]
            bd = abs(v - best)
            for c in centers[1:]:
                d = abs(v - c)
                if d < bd:
                    bd = d
                    best = c
            orow[x] = clamp(best)
    return out


# Задание 3: адаптивный (локальный) порог
def adaptive_threshold(gray, win, method, t_const):
    """Адаптивная пороговая сегментация.

    Для каждого пикселя в окрестности (win x win, нечётное) считается
    статистика C: 'mean' - среднее, 'median' - медиана,
    'minmax' - (min+max)/2. Порог в точке: T_local = C - t_const,
    пиксель светлый (255), если его яркость больше T_local.

    Окна строятся через sliding_window_view (numpy), поэтому
    работает быстро даже для больших изображений.
    """
    gray_array = np.asarray(gray, dtype=np.float64)
    h, w = gray_array.shape
    win = int(win)
    win = max(win, 3)
    if win % 2 == 0:
        win += 1
    r = win // 2

    # дублирование края при дополнении изображения
    pad = np.pad(gray_array, ((r, r), (r, r)), mode="edge")
    out = np.zeros((h, w), dtype=np.uint8)

    for y in range(h):
        # срез (win строк x W столбцов) -> окна (w, win, win)
        row_block = pad[y : y + win, :]
        win_view = sliding_window_view(row_block, (win, win))[0]
        if method == "mean":
            stat = win_view.mean(axis=(1, 2))
        elif method == "median":
            stat = np.median(win_view, axis=(1, 2))
        else:  # minmax
            stat = (win_view.min(axis=(1, 2)) + win_view.max(axis=(1, 2))) / 2.0
        threshold = stat - float(t_const)
        out[y] = (gray_array[y] > threshold).astype(np.uint8) * 255

    return out.tolist()


class ImageLabApp:
    def __init__(self, root):
        self.zoom_bar = None
        self.canvas = None
        self.root = root
        self.root.title("Задание 5")
        self.original_pixels = None
        self.current_pixels = None
        self.img_w = 0
        self.img_h = 0
        self.orig_w = 0
        self.orig_h = 0
        self.zoom = 1.0
        self.photo = None
        self._window_photos = []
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

        self.zoom_bar = tk.Frame(self.canvas, bg="white")
        tk.Button(
            self.zoom_bar, text="+", width=3, command=lambda: self.zoom_image(1.25)
        ).pack(side="left", padx=2, pady=2)
        tk.Button(
            self.zoom_bar, text="−", width=3, command=lambda: self.zoom_image(0.8)
        ).pack(side="left", padx=2, pady=2)
        self.zoom_bar.place(in_=self.canvas, relx=0.0, rely=1.0, anchor="sw", x=8, y=-8)

        panel = tk.Frame(self.root, padx=5, pady=5)
        panel.grid(row=0, column=1, sticky="nsew")

        top = tk.Frame(panel)
        top.grid(row=0, column=0, sticky="ew")

        for text, cmd in [
            ("Загрузить изображение", self.load_image),
            ("Сохранить текущее", self.save_image),
            ("Сбросить к исходному", self.reset_image),
        ]:
            tk.Button(top, text=text, command=cmd).pack(fill="x", pady=2)

        nb = ttk.Notebook(panel)
        nb.grid(row=1, column=0, sticky="nsew")

        tab1 = tk.Frame(nb, padx=4, pady=4)
        tab2 = tk.Frame(nb, padx=4, pady=4)
        tab3 = tk.Frame(nb, padx=4, pady=4)
        nb.add(tab1, text="Задание 1")
        nb.add(tab2, text="Задание 2")
        nb.add(tab3, text="Задание 3")

        self._build_tab1(tab1)
        self._build_tab2(tab2)
        self._build_tab3(tab3)

    # Задание 1: сегментация через края
    def _build_tab1(self, tab):
        tk.Label(
            tab,
            text="Сегментация через поиск неоднородностей:\n"
            "выделяются границы (края) областей -\n"
            "они разделяют изображение на сегменты.",
            justify="left",
        ).pack(anchor="w", pady=4)

        tk.Button(
            tab,
            text="1) Границы Собеля -> сегментация",
            command=self.sobel_segment_window,
        ).pack(fill="x", pady=2)

        tk.Button(
            tab,
            text="1) Края Кэнни -> сегментация",
            command=self.canny_window,
        ).pack(fill="x", pady=2)

    def sobel_segment_window(self):
        """Карта неоднородностей оператором Собеля.

        Порог задаётся в процентах от максимального градиента:
        всё, что слабее - однородные участки (фон).
        """
        if self.current_pixels is None:
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение.")
            return

        top = tk.Toplevel(self.root)
        top.title("1) Границы Собеля")

        fr = tk.Frame(top)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="Порог, % от max градиента:").pack(side="left")
        threshold_var = tk.StringVar(value="10.0")
        tk.Entry(fr, textvariable=threshold_var, width=8).pack(side="left", padx=4)

        def compute():
            try:
                threshold_frac = float(threshold_var.get()) / 100.0
            except ValueError:
                messagebox.showerror("Ошибка", "Порог должен быть числом.")
                return
            gray = rgb_to_gray(self.current_pixels)

            def job():
                return sobel_edges(gray, threshold_frac)

            self.run_in_thread(
                job,
                lambda g: self.show_gray_result(
                    f"Сегментация (Собель, {threshold_frac*100:.0f}%)", g
                ),
            )

        tk.Button(top, text="Построить", command=compute).pack(pady=6)

    def canny_window(self):
        """Края алгоритмом Кэнни: размытие -> градиент ->
        NMS -> гистерезис по двум порогам."""
        if self.current_pixels is None:
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение.")
            return

        top = tk.Toplevel(self.root)
        top.title("1) Края Кэнни")

        fr = tk.Frame(top)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="σ гауссиана:").pack(side="left")
        sig_var = tk.StringVar(value="1.0")
        tk.Entry(fr, textvariable=sig_var, width=6).pack(side="left", padx=4)

        fr = tk.Frame(top)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="Нижний порог, %:").pack(side="left")
        lo_var = tk.StringVar(value="10.0")
        tk.Entry(fr, textvariable=lo_var, width=8).pack(side="left", padx=4)
        tk.Label(fr, text="Верхний порог, %:").pack(side="left", padx=(10, 0))
        hi_var = tk.StringVar(value="30.0")
        tk.Entry(fr, textvariable=hi_var, width=8).pack(side="left", padx=4)

        def compute():
            try:
                sigma = float(sig_var.get())
                lo = float(lo_var.get()) / 100.0
                hi = float(hi_var.get()) / 100.0
                if not (0 <= lo < hi <= 1.0):
                    raise ValueError
            except ValueError:
                messagebox.showerror("Ошибка", "Проверьте числа и 0 <= low < high <= 100.")
                return
            gray = rgb_to_gray(self.current_pixels)

            def job():
                return canny_edges(gray, sigma, lo, hi)

            self.run_in_thread(
                job,
                lambda g: self.show_gray_result(
                    f"Сегментация (Кэнни, {lo*100:.0f}%/{hi*100:.0f}%)", g
                ),
            )

        tk.Button(top, text="Построить", command=compute).pack(pady=6)

    # Задание 2: глобальный порог
    def _build_tab2(self, tab):
        tk.Label(
            tab,
            text="Сегментация с глобальным порогом T:",
            justify="left",
        ).pack(anchor="w", pady=4)

        method_var = tk.StringVar(value="ptile")
        self._method_var = method_var
        tk.Radiobutton(
            tab,
            text="2.1) P-tile (доля пикселей ниже порога)",
            variable=method_var,
            value="ptile",
        ).pack(anchor="w")
        tk.Radiobutton(
            tab,
            text="2.2) Последовательные приближения",
            variable=method_var,
            value="iter",
        ).pack(anchor="w")
        tk.Radiobutton(
            tab,
            text="2.3) k-средних по яркости",
            variable=method_var,
            value="kmeans",
        ).pack(anchor="w")

        fr = tk.Frame(tab)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="P, % (для P-tile):").pack(side="left")
        self._p_var = tk.StringVar(value="50")
        tk.Entry(fr, textvariable=self._p_var, width=6).pack(side="left", padx=4)
        tk.Label(fr, text="k (для k-средних):").pack(side="left", padx=(10, 0))
        self._k_var = tk.StringVar(value="2")
        tk.Entry(fr, textvariable=self._k_var, width=6).pack(side="left", padx=4)

        fr = tk.Frame(tab)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="Сглаживаний гистограммы:").pack(side="left")
        self._sm_var = tk.StringVar(value="0")
        tk.Entry(fr, textvariable=self._sm_var, width=6).pack(side="left", padx=4)

        tk.Button(tab, text="Построить сегментацию", command=self.global_segment).pack(
            fill="x", pady=6
        )
        tk.Button(tab, text="Показать гистограмму", command=self.show_hist_window).pack(
            fill="x", pady=2
        )

    def global_segment(self):
        """Сегментация с глобальным порогом выбранным методом.

        Для 2.2 и 2.3 гистограмма предварительно сглаживается
        заданное число раз: по ней ищутся пики, которые задают
        начальное T (2.2) и центры кластеров (2.3); сглаженные
        веса используются и в самих вычислениях.
        """
        if self.current_pixels is None:
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение.")
            return

        p_txt = self._p_var.get()
        k_txt = self._k_var.get()
        sm_txt = self._sm_var.get()
        method = self._method_var.get()

        try:
            p = float(p_txt)
            k = int(k_txt)
            sm = int(sm_txt)
            if not (0 < p < 100) or k < 2 or sm < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror("Ошибка", "Проверьте параметры: 0<P<100, k>=2, сглаживаний>=0.")
            return

        gray = rgb_to_gray(self.current_pixels)
        hist = image_histogram(gray)
        method_name = {
            "ptile": "P-tile",
            "iter": "приближения",
            "kmeans": "k-средних",
        }[method]

        def job():
            if method == "ptile":
                T = ptile_threshold(hist, p)
                seg = binarize(gray, T)
                marks = [(T, "red")]
                info = f"T = {T:.1f}"
                return seg, hist, marks, info

            # для 2.2 и 2.3 - сглаженная гистограмма и пики
            shist = smooth_histogram(hist, sm)
            peaks = find_peaks(shist)

            if method == "iter":
                init = None
                div = select_diverse_peaks(peaks, 2)
                if len(div) >= 2:
                    # T0 - середина между двумя самыми высокими пиками
                    init = (div[0] + div[1]) / 2.0
                T = iterative_threshold(shist, init=init)
                seg = binarize(gray, T)
                marks = [(T, "red")]
                info = f"T = {T:.1f}"
                return seg, shist, marks, info

            # kmeans
            centers = kmeans_histogram(shist, k, peaks=peaks)
            seg = segment_kmeans(gray, centers)
            # пороги - середины между соседними центрами
            marks = []
            thr_str = []
            for i in range(len(centers) - 1):
                mid = (centers[i] + centers[i + 1]) / 2.0
                marks.append((mid, "red"))
                thr_str.append(f"{mid:.0f}")
            info = "центры: " + ", ".join(f"{c:.0f}" for c in centers)
            if thr_str:
                info += " | пороги: " + ", ".join(thr_str)
            return seg, shist, marks, info

        def done(res):
            seg, hst, marks, info = res
            self.show_gray_result(f"Глобальный порог ({method_name}), {info}", seg)
            self.show_histogram_window(
                f"Гистограмма ({method_name}), {info}", hst, "black", marks=marks
            )

        self.run_in_thread(job, done)

    def show_hist_window(self):
        """Гистограмма текущего (исходного градационного) изображения."""
        if self.current_pixels is None:
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение.")
            return
        gray = rgb_to_gray(self.current_pixels)
        hist = image_histogram(gray)
        self.show_histogram_window("Гистограмма яркости", hist, "black")

    # Задание 3: адаптивный порог
    def _build_tab3(self, tab):
        tk.Label(
            tab,
            text="Адаптивная пороговая сегментация:\n"
            "порог в каждом пикселе = C(окрестность) - T",
            justify="left",
        ).pack(anchor="w", pady=4)

        tk.Label(tab, text="C по окрестности:").pack(anchor="w")
        c_var = tk.StringVar(value="mean")
        for text, val in [
            ("Среднее", "mean"),
            ("Медиана", "median"),
            ("(min+max)/2", "minmax"),
        ]:
            tk.Radiobutton(tab, text=text, variable=c_var, value=val).pack(anchor="w")
        self._c_var = c_var

        fr = tk.Frame(tab)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="Окно k x k (нечётное):").pack(side="left")
        win_var = tk.StringVar(value="15")
        tk.Entry(fr, textvariable=win_var, width=6).pack(side="left", padx=4)

        fr = tk.Frame(tab)
        fr.pack(fill="x", pady=4)
        tk.Label(fr, text="Порог T (вычитается из C):").pack(side="left")
        t_var = tk.StringVar(value="10")
        tk.Entry(fr, textvariable=t_var, width=8).pack(side="left", padx=4)
        self._win_var = win_var
        self._t_var = t_var

        tk.Button(tab, text="Построить сегментацию", command=self.adaptive_segment).pack(
            fill="x", pady=6
        )

    def adaptive_segment(self):
        if self.current_pixels is None:
            messagebox.showwarning("Нет изображения", "Сначала загрузите изображение.")
            return

        try:
            win = int(self._win_var.get())
            t_const = float(self._t_var.get())
            if win < 3:
                raise ValueError
        except ValueError:
            messagebox.showerror("Ошибка", "Окно k>=3, T - число.")
            return

        method = self._c_var.get()
        method_name = {"mean": "среднее", "median": "медиана", "minmax": "(min+max)/2"}[
            method
        ]
        gray = rgb_to_gray(self.current_pixels)

        def job():
            return adaptive_threshold(gray, win, method, t_const)

        self.run_in_thread(
            job,
            lambda g: self.show_gray_result(
                f"Адаптивный порог ({method_name}, k={win}, T={t_const})", g
            ),
        )

    # общие методы
    def load_image(self):
        fname = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                ("Изображения", "*.bmp *.png *.tif *.tiff *.jpg *.jpeg"),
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

    def reset_image(self):
        if self.original_pixels is None:
            return
        self.zoom = 1.0
        self.current_pixels = copy.deepcopy(self.original_pixels)
        self.display_current()

    def update_title(self):
        if not self.img_w or not self.img_h:
            self.root.title("Задание 5")
            return
        text = f"{self.img_w}*{self.img_h}"
        if (self.img_w, self.img_h) != (self.orig_w, self.orig_h):
            text += f" (исходное {self.orig_w}*{self.orig_h})"
        text += f" | масштаб *{self.zoom:.4g}"
        self.root.title(f"Задание 5 - {text}")

    def zoom_image(self, factor):
        if self.current_pixels is None:
            return
        pil = pixels_to_pil(self.current_pixels)
        nw = max(1, round(pil.width * factor))
        nh = max(1, round(pil.height * factor))
        if (nw, nh) == (pil.width, pil.height):
            return
        pil = pil.resize((nw, nh), Image.Resampling.LANCZOS)
        self.img_w, self.img_h = nw, nh
        self.current_pixels = pil_to_pixels(pil)
        self.zoom *= factor
        self.display_current()

    def display_current(self):
        if self.current_pixels is None:
            return
        pil = pixels_to_pil(self.current_pixels)
        self.photo = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
        self.canvas.config(scrollregion=(0, 0, pil.width, pil.height))
        self.update_title()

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

    def run_in_thread(self, func, on_done):
        self.root.config(cursor="watch")

        def worker():
            try:
                result = func()
                err = None
            except (ValueError, TypeError, IndexError, ArithmeticError) as e:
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

    def show_image_window(self, title, pixels):
        top = tk.Toplevel(self.root)
        top.title(title)
        canvas = tk.Canvas(top, bg="gray")
        canvas.pack(fill="both", expand=True)
        pil = pixels_to_pil(pixels)
        photo = ImageTk.PhotoImage(pil)
        canvas.config(width=pil.width, height=pil.height)
        canvas.create_image(0, 0, anchor="nw", image=photo)
        self._window_photos.append(photo)  # держим ссылку, иначе Tk её съест

    def show_histogram_window(self, title, hist, color, marks=None):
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

        # отметки (например, найденные пороги)
        if marks:
            for pos, mcolor in marks:
                x = int(pos * 2)
                canvas.create_line(x, 0, x, h, fill=mcolor, width=2)

        canvas.create_text(10, 10, anchor="nw", text=f"max = {max(hist):.0f}")


if __name__ == "__main__":
    tk_root = tk.Tk()
    app = ImageLabApp(tk_root)
    tk_root.mainloop()
