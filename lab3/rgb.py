import tkinter as tk
from tkinter import ttk, filedialog
import math
from PIL import Image, ImageTk

# ==========================================
# ЯДРО АЛГОРИТМОВ (Чистый Python, RGB)
# ==========================================


def get_pixel(img, y, x):
    """Получение пикселя [R, G, B] с обработкой краев (клонирование границы)"""
    h = len(img)
    w = len(img[0])
    y = max(0, min(h - 1, y))
    x = max(0, min(w - 1, x))
    return img[y][x]


def copy_image(img):
    """Глубокое копирование 3D-списка (RGB)"""
    return [[list(pixel) for pixel in row] for row in img]


def convolve2d(image, kernel):
    """Реализация 2D свертки для RGB (применяется к каждому каналу отдельно)"""
    kh = len(kernel)
    kw = len(kernel[0])
    pad_y = kh // 2
    pad_x = kw // 2

    h = len(image)
    w = len(image[0])
    # Инициализация результата как [0.0, 0.0, 0.0]
    result = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]

    for y in range(h):
        for x in range(w):
            r_sum, g_sum, b_sum = 0.0, 0.0, 0.0
            for ky in range(kh):
                for kx in range(kw):
                    py = y + ky - pad_y
                    px = x + kx - pad_x
                    pixel = get_pixel(image, py, px)
                    k_val = kernel[ky][kx]
                    r_sum += pixel[0] * k_val
                    g_sum += pixel[1] * k_val
                    b_sum += pixel[2] * k_val
            result[y][x] = [r_sum, g_sum, b_sum]
    return result


def median_filter(image, size=3):
    """Медианный фильтр для RGB"""
    pad = size // 2
    h = len(image)
    w = len(image[0])
    result = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]

    for y in range(h):
        for x in range(w):
            window_r, window_g, window_b = [], [], []
            for ky in range(size):
                for kx in range(size):
                    py = y + ky - pad
                    px = x + kx - pad
                    p = get_pixel(image, py, px)
                    window_r.append(p[0])
                    window_g.append(p[1])
                    window_b.append(p[2])

            window_r.sort()
            window_g.sort()
            window_b.sort()
            mid = len(window_r) // 2
            result[y][x] = [window_r[mid], window_g[mid], window_b[mid]]
    return result


def gaussian_kernel(sigma):
    """Генерация ядра Гаусса"""
    radius = int(math.ceil(3 * sigma))
    size = 2 * radius + 1
    kernel = [[0.0] * size for _ in range(size)]
    total = 0.0

    for i in range(size):
        for j in range(size):
            x, y = i - radius, j - radius
            val = math.exp(-(x * x + y * y) / (2 * sigma * sigma))
            kernel[i][j] = val
            total += val

    for i in range(size):
        for j in range(size):
            kernel[i][j] /= total
    return kernel


def sigma_filter(image, sigma, size=3):
    """Сигма-фильтр для RGB (сравнивает евклидово расстояние в цветовом пространстве)"""
    pad = size // 2
    h = len(image)
    w = len(image[0])
    result = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]

    # Порог расстояния (для RGB логично брать корень из 3 умноженный на сигму)
    threshold = 2 * sigma * math.sqrt(3)

    for y in range(h):
        for x in range(w):
            center = image[y][x]
            sum_r, sum_g, sum_b = 0.0, 0.0, 0.0
            count = 0

            for ky in range(size):
                for kx in range(size):
                    py = y + ky - pad
                    px = x + kx - pad
                    val = get_pixel(image, py, px)

                    # Евклидово расстояние между цветами
                    dist = math.sqrt(
                        (val[0] - center[0]) ** 2
                        + (val[1] - center[1]) ** 2
                        + (val[2] - center[2]) ** 2
                    )

                    if dist <= threshold:
                        sum_r += val[0]
                        sum_g += val[1]
                        sum_b += val[2]
                        count += 1

            if count > 0:
                result[y][x] = [sum_r / count, sum_g / count, sum_b / count]
            else:
                result[y][x] = list(center)
    return result


# ==========================================
# ГРАФИЧЕСКИЙ ИНТЕРФЕЙС
# ==========================================


class ImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ПЗ 3: Обработка RGB (Pure Python)")
        self.root.geometry("1100x800")

        self.original_img = None  # 3D список [[[R,G,B], ...], ...]
        self.processed_img = None

        self.setup_ui()

    def setup_ui(self):
        top_frame = tk.Frame(self.root, pady=10)
        top_frame.pack(side=tk.TOP, fill=tk.X)

        tk.Button(
            top_frame,
            text="Загрузить изображение (RGB)",
            command=self.load_image,
            font=("Arial", 12, "bold"),
            bg="#2196F3",
            fg="white",
        ).pack(side=tk.LEFT, padx=20)
        tk.Label(
            top_frame,
            text="⚠️ Внимание: чистый Python медленный, картинка уменьшается до 300x300",
            fg="red",
        ).pack(side=tk.LEFT)

        control_frame = tk.Frame(self.root, width=250)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        notebook = ttk.Notebook(control_frame)
        notebook.pack(fill=tk.BOTH, expand=True)

        self.tab_color = ttk.Frame(notebook)
        self.tab_smooth = ttk.Frame(notebook)
        self.tab_sharp = ttk.Frame(notebook)

        notebook.add(self.tab_color, text="1. Цветность")
        notebook.add(self.tab_smooth, text="2. Сглаживание")
        notebook.add(self.tab_sharp, text="3. Резкость")

        self.build_color_tab()
        self.build_smooth_tab()
        self.build_sharp_tab()

        self.image_frame = tk.Frame(self.root, bg="#333333")
        self.image_frame.pack(
            side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10
        )

        self.lbl_orig = tk.Label(
            self.image_frame, text="Оригинал", bg="#333333", fg="white"
        )
        self.lbl_orig.place(relx=0.25, rely=0.02, anchor=tk.CENTER)

        self.lbl_res = tk.Label(
            self.image_frame, text="Результат", bg="#333333", fg="white"
        )
        self.lbl_res.place(relx=0.75, rely=0.02, anchor=tk.CENTER)

        self.canvas_orig = tk.Label(self.image_frame, bg="#333333")
        self.canvas_orig.place(relx=0.25, rely=0.5, anchor=tk.CENTER)

        self.canvas_res = tk.Label(self.image_frame, bg="#333333")
        self.canvas_res.place(relx=0.75, rely=0.5, anchor=tk.CENTER)

    def build_color_tab(self):
        tk.Button(
            self.tab_color,
            text="1.1 Логарифмическое",
            command=lambda: self.apply_color(1.1),
        ).pack(fill=tk.X, pady=2)
        tk.Label(self.tab_color, text="Гамма (γ):").pack()
        self.gamma_val = tk.DoubleVar(value=0.5)
        tk.Scale(
            self.tab_color,
            variable=self.gamma_val,
            from_=0.1,
            to=3.0,
            resolution=0.1,
            orient=tk.HORIZONTAL,
        ).pack(fill=tk.X)
        tk.Button(
            self.tab_color, text="1.2 Степенное", command=lambda: self.apply_color(1.2)
        ).pack(fill=tk.X, pady=2)
        tk.Label(self.tab_color, text="Порог (T):").pack()
        self.thresh_val = tk.IntVar(value=128)
        tk.Scale(
            self.tab_color,
            variable=self.thresh_val,
            from_=0,
            to=255,
            orient=tk.HORIZONTAL,
        ).pack(fill=tk.X)
        tk.Button(
            self.tab_color,
            text="1.3 Бинарное (по яркости)",
            command=lambda: self.apply_color(1.3),
        ).pack(fill=tk.X, pady=2)

        tk.Label(self.tab_color, text="--- 1.4 Срез ---").pack(pady=5)
        tk.Label(self.tab_color, text="Мин:").pack()
        self.min_val = tk.IntVar(value=50)
        tk.Scale(
            self.tab_color, variable=self.min_val, from_=0, to=255, orient=tk.HORIZONTAL
        ).pack(fill=tk.X)
        tk.Label(self.tab_color, text="Макс:").pack()
        self.max_val = tk.IntVar(value=200)
        tk.Scale(
            self.tab_color, variable=self.max_val, from_=0, to=255, orient=tk.HORIZONTAL
        ).pack(fill=tk.X)
        tk.Button(
            self.tab_color,
            text="1.4.1 (Вне = серый)",
            command=lambda: self.apply_color("1.4.1"),
        ).pack(fill=tk.X, pady=2)
        tk.Button(
            self.tab_color,
            text="1.4.2 (Сохранить как есть)",
            command=lambda: self.apply_color("1.4.2"),
        ).pack(fill=tk.X, pady=2)

    def build_smooth_tab(self):
        tk.Label(self.tab_smooth, text="Размер ядра (k):").pack()
        self.kernel_size = tk.IntVar(value=3)
        tk.Scale(
            self.tab_smooth,
            variable=self.kernel_size,
            from_=3,
            to=5,
            resolution=2,
            orient=tk.HORIZONTAL,
        ).pack(fill=tk.X)
        tk.Button(
            self.tab_smooth,
            text="2.1 Прямоугольный",
            command=lambda: self.apply_smooth("box"),
        ).pack(fill=tk.X, pady=2)
        tk.Button(
            self.tab_smooth,
            text="2.1 Медианный",
            command=lambda: self.apply_smooth("median"),
        ).pack(fill=tk.X, pady=2)

        tk.Label(self.tab_smooth, text="Сигма (σ):").pack()
        self.sigma_val = tk.DoubleVar(value=1.0)
        tk.Scale(
            self.tab_smooth,
            variable=self.sigma_val,
            from_=0.5,
            to=5.0,
            resolution=0.5,
            orient=tk.HORIZONTAL,
        ).pack(fill=tk.X)
        tk.Button(
            self.tab_smooth,
            text="2.2 Фильтр Гаусса",
            command=lambda: self.apply_smooth("gauss"),
        ).pack(fill=tk.X, pady=2)
        tk.Button(
            self.tab_smooth,
            text="2.3 Сигма-фильтр",
            command=lambda: self.apply_smooth("sigma"),
        ).pack(fill=tk.X, pady=2)

        tk.Label(self.tab_smooth, text="---").pack(pady=5)
        tk.Button(
            self.tab_smooth,
            text="2.4 Карта разности",
            command=lambda: self.apply_smooth("diff"),
            bg="#FFC107",
        ).pack(fill=tk.X, pady=5)

    def build_sharp_tab(self):
        tk.Label(self.tab_sharp, text="Коэф. усиления (λ):").pack()
        self.lambda_val = tk.DoubleVar(value=1.0)
        tk.Scale(
            self.tab_sharp,
            variable=self.lambda_val,
            from_=0.1,
            to=3.0,
            resolution=0.1,
            orient=tk.HORIZONTAL,
        ).pack(fill=tk.X)
        tk.Label(self.tab_sharp, text="Размер размытия (σ):").pack()
        self.sharp_sigma = tk.DoubleVar(value=2.0)
        tk.Scale(
            self.tab_sharp,
            variable=self.sharp_sigma,
            from_=1.0,
            to=5.0,
            resolution=0.5,
            orient=tk.HORIZONTAL,
        ).pack(fill=tk.X)
        tk.Button(
            self.tab_sharp, text="3.1 Нерезкое маскирование", command=self.apply_sharp
        ).pack(fill=tk.X, pady=10)

    # --- Логика работы ---
    def load_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")]
        )
        if not file_path:
            return

        # Загружаем как RGB
        img = Image.open(file_path).convert("RGB")

        # Ограничиваем размер для скорости чистого Python
        img.thumbnail((300, 300))

        w, h = img.size
        pixels = list(img.getdata())

        # Формируем 3D список
        self.original_img = []
        for y in range(h):
            row = []
            for x in range(w):
                p = pixels[y * w + x]
                row.append([float(p[0]), float(p[1]), float(p[2])])
            self.original_img.append(row)

        self.processed_img = copy_image(self.original_img)
        self.update_display()

    def update_display(self):
        if self.original_img is None:
            return
        h = len(self.original_img)
        w = len(self.original_img[0])

        # Собираем обратно в плоский список кортежей для PIL
        orig_flat = [
            tuple(int(max(0, min(255, c))) for c in p)
            for row in self.original_img
            for p in row
        ]
        res_flat = [
            tuple(int(max(0, min(255, c))) for c in p)
            for row in self.processed_img
            for p in row
        ]

        orig_pil = Image.new("RGB", (w, h))
        orig_pil.putdata(orig_flat)

        res_pil = Image.new("RGB", (w, h))
        res_pil.putdata(res_flat)

        self.tk_orig = ImageTk.PhotoImage(orig_pil)
        self.tk_res = ImageTk.PhotoImage(res_pil)

        self.canvas_orig.config(image=self.tk_orig)
        self.canvas_res.config(image=self.tk_res)

    # ==========================================
    # ФУНКЦИИ ЗАДАНИй
    # ==========================================

    def apply_color(self, mode):
        if self.original_img is None:
            return
        self.root.config(cursor="watch")  # Курсор ожидания
        self.root.update()

        I = self.original_img
        h = len(I)
        w = len(I[0])

        # Находим максимальную яркость для коэффициентов (в RGB)
        max_val = max([max(p) for row in I for p in row])
        if max_val == 0:
            max_val = 1

        res = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]

        if mode == 1.1:  # Логарифм
            c = 255.0 / math.log(1 + max_val)
            for y in range(h):
                for x in range(w):
                    p = I[y][x]
                    res[y][x] = [
                        c * math.log(1 + p[0]),
                        c * math.log(1 + p[1]),
                        c * math.log(1 + p[2]),
                    ]

        elif mode == 1.2:  # Гамма
            gamma = self.gamma_val.get()
            c = 255.0 / (max_val**gamma)
            for y in range(h):
                for x in range(w):
                    p = I[y][x]
                    res[y][x] = [
                        c * (p[0] ** gamma),
                        c * (p[1] ** gamma),
                        c * (p[2] ** gamma),
                    ]

        elif mode == 1.3:  # Бинарное по яркости
            T = self.thresh_val.get()
            for y in range(h):
                for x in range(w):
                    p = I[y][x]
                    # Переводим RGB в оттенки серого для сравнения с порогом
                    lum = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
                    val = 255.0 if lum > T else 0.0
                    res[y][x] = [val, val, val]

        elif mode in ["1.4.1", "1.4.2"]:  # Срез
            r_min, r_max = self.min_val.get(), self.max_val.get()
            for y in range(h):
                for x in range(w):
                    p = I[y][x]
                    lum = 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2]
                    if r_min <= lum <= r_max:
                        res[y][x] = list(p)
                    else:
                        if mode == "1.4.1":
                            res[y][x] = [128.0, 128.0, 128.0]  # Замена на серый
                        else:
                            res[y][x] = list(p)  # Оставить как есть

        self.processed_img = res
        self.update_display()
        self.root.config(cursor="")

    def apply_smooth(self, mode):
        if self.original_img is None:
            return
        self.root.config(cursor="watch")
        self.root.update()

        I = self.original_img
        k = self.kernel_size.get()

        if mode == "box":
            kernel = [[1.0 / (k * k)] * k for _ in range(k)]
            self.processed_img = convolve2d(I, kernel)
        elif mode == "median":
            self.processed_img = median_filter(I, k)
        elif mode == "gauss":
            self.processed_img = convolve2d(I, gaussian_kernel(self.sigma_val.get()))
        elif mode == "sigma":
            self.processed_img = sigma_filter(I, self.sigma_val.get(), k)
        elif mode == "diff":
            filtered = convolve2d(I, gaussian_kernel(self.sigma_val.get()))
            h = len(I)
            w = len(I[0])
            diff = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]
            for y in range(h):
                for x in range(w):
                    # Разность для каждого канала
                    diff[y][x] = [
                        abs(I[y][x][0] - filtered[y][x][0]) * 3.0,
                        abs(I[y][x][1] - filtered[y][x][1]) * 3.0,
                        abs(I[y][x][2] - filtered[y][x][2]) * 3.0,
                    ]
            self.processed_img = diff

        self.update_display()
        self.root.config(cursor="")

    def apply_sharp(self):
        if self.original_img is None:
            return
        self.root.config(cursor="watch")
        self.root.update()

        I = self.original_img
        lam = self.lambda_val.get()
        sigma = self.sharp_sigma.get()

        blurred = convolve2d(I, gaussian_kernel(sigma))

        h = len(I)
        w = len(I[0])
        sharpened = [[[0.0, 0.0, 0.0] for _ in range(w)] for _ in range(h)]

        for y in range(h):
            for x in range(w):
                for c in range(3):
                    sharpened[y][x][c] = I[y][x][c] + lam * (
                        I[y][x][c] - blurred[y][x][c]
                    )

        self.processed_img = sharpened
        self.update_display()
        self.root.config(cursor="")


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageApp(root)
    root.mainloop()
