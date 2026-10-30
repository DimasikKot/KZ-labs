import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# ==========================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ (СВОЯ РЕАЛИЗАЦИЯ)
# ==========================================

def load_image(path):
    """Загрузка изображения в оттенках серого"""
    img = Image.open(path).convert('L')
    return np.array(img, dtype=np.float64)

def save_image(img, path):
    """Сохранение изображения"""
    img_clipped = np.clip(img, 0, 255).astype(np.uint8)
    Image.fromarray(img_clipped).save(path)

def convolve2d(image, kernel):
    """Собственная реализация 2D свертки (без cv2)"""
    kh, kw = kernel.shape
    ph, pw = kh // 2, kw // 2
    # Паддинг (добавление краев)
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode='edge')
    output = np.zeros_like(image)
    
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            window = padded[i:i+kh, j:j+kw]
            output[i, j] = np.sum(window * kernel)
    return output

def median_filter(image, size=3):
    """Собственный медианный фильтр"""
    ph = size // 2
    padded = np.pad(image, ((ph, ph), (ph, ph)), mode='edge')
    output = np.zeros_like(image)
    
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            window = padded[i:i+size, j:j+size]
            output[i, j] = np.median(window)
    return output

def gaussian_kernel(sigma):
    """Генерация ядра Гаусса по правилу 3 сигм"""
    radius = int(np.ceil(3 * sigma))
    size = 2 * radius + 1
    kernel = np.zeros((size, size))
    
    for i in range(size):
        for j in range(size):
            x = i - radius
            y = j - radius
            kernel[i, j] = np.exp(-(x**2 + y**2) / (2 * sigma**2))
            
    return kernel / np.sum(kernel) # Нормировка

def sigma_filter(image, sigma):
    """Реализация сигма-фильтра"""
    size = 3 # или 5
    ph = size // 2
    padded = np.pad(image, ((ph, ph), (ph, ph)), mode='edge')
    output = np.zeros_like(image)
    
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            window = padded[i:i+size, j:j+size]
            center_val = image[i, j]
            # Отбираем пиксели, отличающиеся не более чем на 2*sigma
            mask = np.abs(window - center_val) <= 2 * sigma
            if np.sum(mask) > 0:
                output[i, j] = np.mean(window[mask])
            else:
                output[i, j] = center_val
    return output

# ==========================================
# МОДУЛЬ 1: ЦВЕТНОСТЬ
# ==========================================
def module_1_color(I):
    print("Выполняется Модуль 1: Цветность...")
    max_val = np.max(I)
    
    # 1.1 Логарифмическое преобразование
    c_log = 255.0 / np.log(1 + max_val)
    I_log = c_log * np.log(1 + I)
    
    # 1.2 Степенное преобразование (гамма)
    gamma = 0.5 # произвольное значение
    c_gamma = 255.0 / (max_val ** gamma)
    I_gamma = c_gamma * (I ** gamma)
    
    # 1.3 Бинарное преобразование
    threshold = 128
    I_bin = np.where(I > threshold, 255, 0)
    
    # 1.4 Вырезание диапазона
    r_min, r_max = 50, 150
    I_slice_const = np.copy(I)
    I_slice_const[(I < r_min) | (I > r_max)] = 50 # 1.4.1 Константа
    
    I_slice_keep = np.copy(I)
    # 1.4.2 Сохранение в исходном виде (по сути, просто оставляем как есть, 
    # но для наглядности можно инвертировать или затемнить вне диапазона,
    # если требуется именно "обработать". В задании сказано "сохранены в исходном виде" - значит просто копия)
    
    # Визуализация
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes[0, 0].imshow(I, cmap='gray'); axes[0, 0].set_title('Оригинал')
    axes[0, 1].imshow(I_log, cmap='gray'); axes[0, 1].set_title('Логарифмическое')
    axes[0, 2].imshow(I_gamma, cmap='gray'); axes[0, 2].set_title(f'Гамма = {gamma}')
    axes[1, 0].imshow(I_bin, cmap='gray'); axes[1, 0].set_title(f'Бинарное (T={threshold})')
    axes[1, 1].imshow(I_slice_const, cmap='gray'); axes[1, 1].set_title('Срез (константа)')
    axes[1, 2].imshow(I_slice_keep, cmap='gray'); axes[1, 2].set_title('Срез (сохранение)')
    
    for ax in axes.flatten(): ax.axis('off')
    plt.tight_layout()
    plt.show()

# ==========================================
# МОДУЛЬ 2: СГЛАЖИВАНИЕ
# ==========================================
def module_2_smoothing(I_noised):
    print("Выполняется Модуль 2: Сглаживание...")
    
    # 2.1 Прямоугольный и медианный
    box_kernel_3 = np.ones((3, 3)) / 9.0
    I_box_3 = convolve2d(I_noised, box_kernel_3)
    
    I_median_3 = median_filter(I_noised, size=3)
    
    # 2.2 Фильтр Гаусса (3 sigma)
    sigma_1 = 1.0
    sigma_2 = 2.0
    I_gauss_1 = convolve2d(I_noised, gaussian_kernel(sigma_1))
    I_gauss_2 = convolve2d(I_noised, gaussian_kernel(sigma_2))
    
    # 2.3 Сигма-фильтр
    I_sigma_1 = sigma_filter(I_noised, sigma=10)
    
    # 2.4 Карта абсолютной разности (для оценки качества)
    diff_gauss = np.abs(I_noised - I_gauss_2)
    
    # Визуализация
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes[0, 0].imshow(I_noised, cmap='gray'); axes[0, 0].set_title('Зашумленное')
    axes[0, 1].imshow(I_box_3, cmap='gray'); axes[0, 1].set_title('Box 3x3')
    axes[0, 2].imshow(I_median_3, cmap='gray'); axes[0, 2].set_title('Медианный 3x3')
    axes[1, 0].imshow(I_gauss_1, cmap='gray'); axes[1, 0].set_title(f'Гаусс (σ={sigma_1})')
    axes[1, 1].imshow(I_gauss_2, cmap='gray'); axes[1, 1].set_title(f'Гаусс (σ={sigma_2})')
    axes[1, 2].imshow(diff_gauss, cmap='hot'); axes[1, 2].set_title('Карта разности (σ=2)')
    
    for ax in axes.flatten(): ax.axis('off')
    plt.tight_layout()
    plt.show()

# ==========================================
# МОДУЛЬ 3: РЕЗКОСТЬ
# ==========================================
def module_3_sharpening(I_antialiased):
    print("Выполняется Модуль 3: Резкость...")
    
    # 3.1 Нерезкое маскирование
    # Берем сглаженное изображение как базу
    I_blurred = convolve2d(I_antialiased, gaussian_kernel(sigma=2.0))
    
    # 3.2 Сравнение при разных k (размер ядра сглаживания) и lambda
    lambdas = [0.5, 1.5]
    kernels_sigma = [1.0, 3.0]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    idx = 0
    for lam in lambdas:
        for sig in kernels_sigma:
            # Размытие с текущим k (sigma)
            I_blur_temp = convolve2d(I_antialiased, gaussian_kernel(sigma=sig))
            # Формула резкости
            I_sharp = I_antialiased + lam * (I_antialiased - I_blur_temp)
            I_sharp = np.clip(I_sharp, 0, 255)
            
            r, c = idx // 2, idx % 2
            axes[r, c].imshow(I_sharp, cmap='gray')
            axes[r, c].set_title(f'Unsharp: λ={lam}, σ={sig}')
            axes[r, c].axis('off')
            idx += 1
            
    plt.tight_layout()
    plt.show()

# ==========================================
# ЗАПУСК (Имитация работы программы)
# ==========================================
if __name__ == "__main__":
    # Создадим тестовые изображения (синтетические), 
    # так как у меня нет ваших файлов.
    print("Генерация тестовых изображений...")
    base_img = np.zeros((300, 300))
    base_img[50:150, 50:150] = 255
    base_img[150:250, 150:250] = 128
    base_img[100:200, 100:200] = 200
    
    # Немного градиента
    for i in range(300):
        base_img[i, :] += (i % 50) * 2
    base_img = np.clip(base_img, 0, 255)
    
    # Имитация шума
    noise = np.random.normal(0, 20, base_img.shape)
    I_noised = np.clip(base_img + noise, 0, 255)
    
    # I_antialiased - просто сглаженная база
    I_antialiased = convolve2d(I_noised, gaussian_kernel(1.0))
    
    # Запуск модулей
    module_1_color(base_img)
    module_2_smoothing(I_noised)
    module_3_sharpening(I_antialiased)
    
    print("Готово! Вы можете заменить генерацию на загрузку своих файлов через load_image('путь_к_файлу')")