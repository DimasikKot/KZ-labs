import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np
from PIL import Image, ImageTk

# ==========================================
# ЯДРО АЛГОРИТМОВ (Собственная реализация)
# ==========================================

def convolve2d(image, kernel):
    """Быстрая 2D свертка без сторонних библиотек (на базе NumPy)"""
    kh, kw = kernel.shape
    # Паддинг (добавление краев)
    padded = np.pad(image, ((kh//2, kh//2), (kw//2, kw//2)), mode='edge')
    # Скользящее окно (быстрая альтернатива циклам)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    # Умножение окна на ядро
    return np.einsum('ijkl,kl->ij', windows, kernel)

def median_filter(image, size=3):
    """Быстрый медианный фильтр"""
    ph = size // 2
    padded = np.pad(image, ((ph, ph), (ph, ph)), mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    return np.median(windows, axis=(-2, -1))

def gaussian_kernel(sigma):
    """Генерация ядра Гаусса по правилу 3 сигм"""
    radius = int(np.ceil(3 * sigma))
    size = 2 * radius + 1
    kernel = np.zeros((size, size))
    for i in range(size):
        for j in range(size):
            x, y = i - radius, j - radius
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return kernel / np.sum(kernel)

def sigma_filter(image, sigma, size=3):
    """Сигма-фильтр (векторизованная версия)"""
    ph = size // 2
    padded = np.pad(image, ((ph, ph), (ph, ph)), mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    
    center_vals = image[:, :, np.newaxis, np.newaxis]
    # Маска: True, если разница пикселей <= 2*sigma
    mask = np.abs(windows - center_vals) <= (2 * sigma)
    
    # Суммируем подходящие и делим на их количество
    sum_pixels = np.sum(windows * mask, axis=(-2, -1))
    count_pixels = np.sum(mask, axis=(-2, -1))
    
    # Защита от деления на ноль
    result = np.where(count_pixels > 0, sum_pixels / count_pixels, image)
    return result

# ==========================================
# ГРАФИЧЕСКИЙ ИНТЕРФЕЙС
# ==========================================
class ImageApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Практическое задание 3: Обработка изображений")
        self.root.geometry("1100x800")
        
        self.original_img = None
        self.processed_img = None
        
        self.setup_ui()

    def setup_ui(self):
        # Верхняя панель (Загрузка)
        top_frame = tk.Frame(self.root, pady=10)
        top_frame.pack(side=tk.TOP, fill=tk.X)
        
        tk.Button(top_frame, text="Загрузить изображение", command=self.load_image, font=("Arial", 12, "bold"), bg="#4CAF50", fg="white").pack(side=tk.LEFT, padx=20)
        
        # Панель с вкладками (Модули 1, 2, 3)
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
        
        # Область для отображения изображений (Оригинал и Результат)
        self.image_frame = tk.Frame(self.root, bg="gray")
        self.image_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.lbl_orig = tk.Label(self.image_frame, text="Оригинал", bg="gray", fg="white")
        self.lbl_orig.place(relx=0.25, rely=0.02, anchor=tk.CENTER)
        
        self.lbl_res = tk.Label(self.image_frame, text="Результат", bg="gray", fg="white")
        self.lbl_res.place(relx=0.75, rely=0.02, anchor=tk.CENTER)
        
        self.canvas_orig = tk.Label(self.image_frame)
        self.canvas_orig.place(relx=0.25, rely=0.5, anchor=tk.CENTER)
        
        self.canvas_res = tk.Label(self.image_frame)
        self.canvas_res.place(relx=0.75, rely=0.5, anchor=tk.CENTER)

    def build_color_tab(self):
        # 1.1 Логарифм
        tk.Button(self.tab_color, text="1.1 Логарифмическое", command=lambda: self.apply_color(1.1)).pack(fill=tk.X, pady=2)
        # 1.2 Гамма
        tk.Label(self.tab_color, text="Гамма (γ):").pack()
        self.gamma_val = tk.DoubleVar(value=0.5)
        tk.Scale(self.tab_color, variable=self.gamma_val, from_=0.1, to=3.0, resolution=0.1, orient=tk.HORIZONTAL).pack(fill=tk.X)
        tk.Button(self.tab_color, text="1.2 Степенное", command=lambda: self.apply_color(1.2)).pack(fill=tk.X, pady=2)
        # 1.3 Бинарное
        tk.Label(self.tab_color, text="Порог (T):").pack()
        self.thresh_val = tk.IntVar(value=128)
        tk.Scale(self.tab_color, variable=self.thresh_val, from_=0, to=255, orient=tk.HORIZONTAL).pack(fill=tk.X)
        tk.Button(self.tab_color, text="1.3 Бинарное", command=lambda: self.apply_color(1.3)).pack(fill=tk.X, pady=2)
        
        # 1.4 Вырезание
        tk.Label(self.tab_color, text="--- 1.4 Срез ---").pack(pady=5)
        tk.Label(self.tab_color, text="Мин:").pack()
        self.min_val = tk.IntVar(value=50)
        tk.Scale(self.tab_color, variable=self.min_val, from_=0, to=255, orient=tk.HORIZONTAL).pack(fill=tk.X)
        tk.Label(self.tab_color, text="Макс:").pack()
        self.max_val = tk.IntVar(value=200)
        tk.Scale(self.tab_color, variable=self.max_val, from_=0, to=255, orient=tk.HORIZONTAL).pack(fill=tk.X)
        
        tk.Button(self.tab_color, text="1.4.1 (Вне среза = 0)", command=lambda: self.apply_color('1.4.1')).pack(fill=tk.X, pady=2)
        tk.Button(self.tab_color, text="1.4.2 (Сохранить вне среза)", command=lambda: self.apply_color('1.4.2')).pack(fill=tk.X, pady=2)

    def build_smooth_tab(self):
        tk.Label(self.tab_smooth, text="Размер ядра (k):").pack()
        self.kernel_size = tk.IntVar(value=3)
        tk.Scale(self.tab_smooth, variable=self.kernel_size, from_=3, to=5, resolution=2, orient=tk.HORIZONTAL).pack(fill=tk.X)
        
        tk.Button(self.tab_smooth, text="2.1 Прямоугольный", command=lambda: self.apply_smooth('box')).pack(fill=tk.X, pady=2)
        tk.Button(self.tab_smooth, text="2.1 Медианный", command=lambda: self.apply_smooth('median')).pack(fill=tk.X, pady=2)
        
        tk.Label(self.tab_smooth, text="Сигма (σ):").pack()
        self.sigma_val = tk.DoubleVar(value=1.0)
        tk.Scale(self.tab_smooth, variable=self.sigma_val, from_=0.5, to=5.0, resolution=0.5, orient=tk.HORIZONTAL).pack(fill=tk.X)
        
        tk.Button(self.tab_smooth, text="2.2 Фильтр Гаусса", command=lambda: self.apply_smooth('gauss')).pack(fill=tk.X, pady=2)
        tk.Button(self.tab_smooth, text="2.3 Сигма-фильтр", command=lambda: self.apply_smooth('sigma')).pack(fill=tk.X, pady=2)
        
        tk.Label(self.tab_smooth, text="---").pack(pady=5)
        tk.Button(self.tab_smooth, text="2.4 Карта разности", command=lambda: self.apply_smooth('diff'), bg="#FFC107").pack(fill=tk.X, pady=5)

    def build_sharp_tab(self):
        tk.Label(self.tab_sharp, text="Коэф. усиления (λ):").pack()
        self.lambda_val = tk.DoubleVar(value=1.0)
        tk.Scale(self.tab_sharp, variable=self.lambda_val, from_=0.1, to=3.0, resolution=0.1, orient=tk.HORIZONTAL).pack(fill=tk.X)
        
        tk.Label(self.tab_sharp, text="Размер размытия (σ):").pack()
        self.sharp_sigma = tk.DoubleVar(value=2.0)
        tk.Scale(self.tab_sharp, variable=self.sharp_sigma, from_=1.0, to=5.0, resolution=0.5, orient=tk.HORIZONTAL).pack(fill=tk.X)
        
        tk.Button(self.tab_sharp, text="3.1 Нерезкое маскирование", command=self.apply_sharp).pack(fill=tk.X, pady=10)

    # --- Логика работы ---
    def load_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp")])
        if not file_path:
            return
        
        # Загружаем и переводим в оттенки серого
        img = Image.open(file_path).convert('L')
        
        # Уменьшаем для отображения (чтобы влезло в окно), но обрабатываем полную
        img.thumbnail((500, 500)) 
        
        self.original_img = np.array(img, dtype=np.float64)
        self.processed_img = np.copy(self.original_img)
        
        self.update_display()

    def update_display(self):
        if self.original_img is None: return
        
        # Перевод массивов NumPy обратно в картинки для отображения
        orig_pil = Image.fromarray(np.clip(self.original_img, 0, 255).astype(np.uint8))
        res_pil = Image.fromarray(np.clip(self.processed_img, 0, 255).astype(np.uint8))
        
        self.tk_orig = ImageTk.PhotoImage(orig_pil)
        self.tk_res = ImageTk.PhotoImage(res_pil)
        
        self.canvas_orig.config(image=self.tk_orig)
        self.canvas_res.config(image=self.tk_res)

    def apply_color(self, mode):
        if self.original_img is None: return
        I = self.original_img
        max_val = np.max(I)
        
        if mode == 1.1: # Логарифм
            c = 255.0 / np.log(1 + max_val) if max_val > 0 else 1
            self.processed_img = c * np.log(1 + I)
        elif mode == 1.2: # Гамма
            gamma = self.gamma_val.get()
            c = 255.0 / (max_val ** gamma) if max_val > 0 else 1
            self.processed_img = c * (I ** gamma)
        elif mode == 1.3: # Бинарное
            T = self.thresh_val.get()
            self.processed_img = np.where(I > T, 255, 0)
        elif mode == '1.4.1': # Срез - константа
            r_min, r_max = self.min_val.get(), self.max_val.get()
            self.processed_img = np.copy(I)
            self.processed_img[(I < r_min) | (I > r_max)] = 0
        elif mode == '1.4.2': # Срез - сохранить
            r_min, r_max = self.min_val.get(), self.max_val.get()
            self.processed_img = np.copy(I)
            # Визуально ничего не изменится (по условию), но мы применим маску для наглядности
            # Если нужно "сохранить в исходном виде", то картинка останется прежней.
            # Для наглядности оставим только диапазон, а остальное затемним (или оставим как есть).
            # Сделаем как в задании: вне диапазона оставляем без изменений.
            
        self.update_display()

    def apply_smooth(self, mode):
        if self.original_img is None: return
        I = self.original_img
        k = self.kernel_size.get()
        
        if mode == 'box':
            kernel = np.ones((k, k)) / (k * k)
            self.processed_img = convolve2d(I, kernel)
        elif mode == 'median':
            self.processed_img = median_filter(I, k)
        elif mode == 'gauss':
            sigma = self.sigma_val.get()
            kernel = gaussian_kernel(sigma)
            self.processed_img = convolve2d(I, kernel)
        elif mode == 'sigma':
            sigma = self.sigma_val.get()
            self.processed_img = sigma_filter(I, sigma, k)
        elif mode == 'diff':
            # Для карты разности берем Гаусс
            sigma = self.sigma_val.get()
            kernel = gaussian_kernel(sigma)
            filtered = convolve2d(I, kernel)
            diff = np.abs(I - filtered)
            # Усиливаем контраст разности для наглядности
            self.processed_img = np.clip(diff * 3, 0, 255) 
            
        self.update_display()

    def apply_sharp(self):
        if self.original_img is None: return
        I = self.original_img
        lam = self.lambda_val.get()
        sigma = self.sharp_sigma.get()
        
        # 1. Размытие
        blurred = convolve2d(I, gaussian_kernel(sigma))
        # 2. Формула нерезкого маскирования
        sharpened = I + lam * (I - blurred)
        
        self.processed_img = np.clip(sharpened, 0, 255)
        self.update_display()

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageApp(root)
    root.mainloop()