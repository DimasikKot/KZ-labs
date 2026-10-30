import tkinter as tk
from tkinter import ttk, filedialog
import math
from PIL import Image, ImageTk

# ==========================================
# ЯДРО АЛГОРИТМОВ (Чистый Python, RGB)
# ==========================================


def get_pixel(img, y, x):
    """Получение пикселя с обработкой краев (клонирование границы)"""
    h = len(img)
    w = len(img[0])
    y = max(0, min(h - 1, y))
    x = max(0, min(w - 1, x))
    return img[y][x]


def copy_image(img):
    """Глубокое копирование двумерного списка"""
    return [row[:] for row in img]


def convolve2d(image, kernel):
    """Реализация 2D свертки с нуля на циклах"""
    kh = len(kernel)
    kw = len(kernel[0])
    pad_y = kh // 2
    pad_x = kw // 2

    h = len(image)
    w = len(image[0])
    result = [[0.0] * w for _ in range(h)]

    for y in range(h):
        for x in range(w):
            val = 0.0
            for ky in range(kh):
                for kx in range(kw):
                    py = y + ky - pad_y
                    px = x + kx - pad_x
                    val += get_pixel(image, py, px) * kernel[ky][kx]
            result[y][x] = val
    return result


def median_filter(image, size=3):
    """Медианный фильтр на списках"""
    pad = size // 2
    h = len(image)
    w = len(image[0])
    result = [[0.0] * w for _ in range(h)]

    for y in range(h):
        for x in range(w):
            window = []
            for ky in range(size):
                for kx in range(size):
                    py = y + ky - pad
                    px = x + kx - pad
                    window.append(get_pixel(image, py, px))
            window.sort()
            result[y][x] = window[len(window) // 2]
    return result


def gaussian_kernel(sigma):
    """Генерация ядра Гаусса (список списков)"""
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

    # Нормировка
    for i in range(size):
        for j in range(size):
            kernel[i][j] /= total
    return kernel


def sigma_filter(image, sigma, size=3):
    """Сигма-фильтр на списках"""
    pad = size // 2
    h = len(image)
    w = len(image[0])
    result = [[0.0] * w for _ in range(h)]

    for y in range(h):
        for x in range(w):
            center_val = image[y][x]
            pixel_sum = 0.0
            count = 0

            for ky in range(size):
                for kx in range(size):
                    py = y + ky - pad
                    px = x + kx - pad
                    val = get_pixel(image, py, px)

                    # Если разница меньше 2 сигм, учитываем пиксель
                    if abs(val - center_val) <= (2 * sigma):
                        pixel_sum += val
                        count += 1

            result[y][x] = pixel_sum / count if count > 0 else center_val
    return result


# ==========================================
# ГРАФИЧЕСКИЙ ИНТЕРФЕЙС
# ==========================================


class ImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Практическое задание 3 (Pure Python, без NumPy)")
        self.root.geometry("1100x800")

        self.original_img = None  # Двумерный список
        self.processed_img = None

        self.setup_ui()

    def setup_ui(self):
        top_frame = tk.Frame(self.root, pady=10)
        top_frame.pack(side=tk.TOP, fill=tk.X)

        tk.Button(
            top_frame,
            text="Загрузить изображение",
            command=self.load_image,
            font=("Arial", 12, "bold"),
            bg="#4CAF50",
            fg="white",
        ).pack(side=tk.LEFT, padx=20)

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

        self.image_frame = tk.Frame(self.root, bg="gray")
        self.image_frame.pack(
            side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10
        )

        self.lbl_orig = tk.Label(
            self.image_frame, text="Оригинал", bg="gray", fg="white"
        )
        self.lbl_orig.place(relx=0.25, rely=0.02, anchor=tk.CENTER)

        self.lbl_res = tk.Label(
            self.image_frame, text="Результат", bg="gray", fg="white"
        )
        self.lbl_res.place(relx=0.75, rely=0.02, anchor=tk.CENTER)

        self.canvas_orig = tk.Label(self.image_frame)
        self.canvas_orig.place(relx=0.25, rely=0.5, anchor=tk.CENTER)

        self.canvas_res = tk.Label(self.image_frame)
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
            self.tab_color, text="1.3 Бинарное", command=lambda: self.apply_color(1.3)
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
            text="1.4.1 (Вне среза = 0)",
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

        img = Image.open(file_path).convert("L")
        # Уменьшаем для скорости работы чистого Python (иначе будет думать вечность)
        img.thumbnail((400, 400))

        # Конвертация PIL Image в двумерный список Python
        w, h = img.size
        pixels = list(img.get_flattened_data())
        self.original_img = [pixels[i * w : (i + 1) * w] for i in range(h)]
        self.original_img = [[float(p) for p in row] for row in self.original_img]

        self.processed_img = copy_image(self.original_img)
        self.update_display()

    def update_display(self):
        if self.original_img is None:
            return
        h = len(self.original_img)
        w = len(self.original_img[0])

        # Конвертация обратно в картинку
        orig_flat = [int(max(0, min(255, p))) for row in self.original_img for p in row]
        res_flat = [int(max(0, min(255, p))) for row in self.processed_img for p in row]

        orig_pil = Image.new("L", (w, h))
        orig_pil.putdata(orig_flat)

        res_pil = Image.new("L", (w, h))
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
        I = self.original_img
        h = len(I)
        w = len(I[0])

        # Поиск максимума
        max_val = max([max(row) for row in I])
        if max_val == 0:
            max_val = 1

        res = [[0.0] * w for _ in range(h)]

        if mode == 1.1:  # Логарифм
            c = 255.0 / math.log(1 + max_val)
            for y in range(h):
                for x in range(w):
                    res[y][x] = c * math.log(1 + I[y][x])

        elif mode == 1.2:  # Гамма
            gamma = self.gamma_val.get()
            c = 255.0 / (max_val**gamma)
            for y in range(h):
                for x in range(w):
                    res[y][x] = c * (I[y][x] ** gamma)

        elif mode == 1.3:  # Бинарное
            T = self.thresh_val.get()
            for y in range(h):
                for x in range(w):
                    res[y][x] = 255.0 if I[y][x] > T else 0.0

        elif mode == "1.4.1" or mode == "1.4.2":  # Срез
            r_min, r_max = self.min_val.get(), self.max_val.get()
            for y in range(h):
                for x in range(w):
                    if mode == "1.4.1":
                        # Вне диапазона -> 0
                        res[y][x] = I[y][x] if (r_min <= I[y][x] <= r_max) else 0.0
                    else:
                        # Сохранить как есть (по факту копия)
                        res[y][x] = I[y][x]

        self.processed_img = res
        self.update_display()

    def apply_smooth(self, mode):
        if self.original_img is None:
            return
        I = self.original_img
        k = self.kernel_size.get()

        if mode == "box":
            kernel = [[1.0 / (k * k)] * k for _ in range(k)]
            self.processed_img = convolve2d(I, kernel)

        elif mode == "median":
            self.processed_img = median_filter(I, k)

        elif mode == "gauss":
            sigma = self.sigma_val.get()
            kernel = gaussian_kernel(sigma)
            self.processed_img = convolve2d(I, kernel)

        elif mode == "sigma":
            sigma = self.sigma_val.get()
            self.processed_img = sigma_filter(I, sigma, k)

        elif mode == "diff":
            sigma = self.sigma_val.get()
            kernel = gaussian_kernel(sigma)
            filtered = convolve2d(I, kernel)

            h = len(I)
            w = len(I[0])
            diff = [
                [abs(I[y][x] - filtered[y][x]) * 3.0 for x in range(w)]
                for y in range(h)
            ]
            self.processed_img = diff

        self.update_display()

    def apply_sharp(self):
        if self.original_img is None:
            return
        I = self.original_img
        lam = self.lambda_val.get()
        sigma = self.sharp_sigma.get()

        blurred = convolve2d(I, gaussian_kernel(sigma))

        h = len(I)
        w = len(I[0])
        sharpened = [[0.0] * w for _ in range(h)]

        # Формула: I + λ * (I - blur)
        for y in range(h):
            for x in range(w):
                sharpened[y][x] = I[y][x] + lam * (I[y][x] - blurred[y][x])

        self.processed_img = sharpened
        self.update_display()


if __name__ == "__main__":
    root = tk.Tk()
    app = ImageApp(root)
    root.mainloop()
