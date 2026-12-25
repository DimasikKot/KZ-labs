import cv2
import numpy as np
import torch
from PIL import Image


def preprocess_face(image, target_size=(48, 48)):
    """
    Предобработка изображения лица для распознавания эмоций.
    
    Аргументы:
        image: Входное изображение (numpy array или PIL Image)
        target_size: Целевой размер выходного изображения
    
    Возвращает:
        Предобработанный тензор изображения
    """
    # Конвертируем в numpy array, если это PIL Image
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Конвертируем в оттенки серого, если нужно
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Изменяем размер до целевого
    image = cv2.resize(image, target_size)
    
    # Нормализуем в [0, 1]
    image = image.astype(np.float32) / 255.0
    
    # Нормализуем в [-1, 1]
    image = (image - 0.5) / 0.5
    
    # Добавляем размерность канала и конвертируем в тензор
    image = torch.from_numpy(image).unsqueeze(0)
    
    return image


def denormalize_image(tensor):
    """
    Денормализация тензора изображения для визуализации.
    
    Аргументы:
        tensor: Нормализованный тензор изображения
    
    Возвращает:
        Денормализованный numpy array
    """
    # Конвертируем в numpy
    image = tensor.squeeze().cpu().numpy()
    
    # Денормализуем из [-1, 1] в [0, 1]
    image = (image * 0.5) + 0.5
    
    # Масштабируем в [0, 255]
    image = (image * 255).astype(np.uint8)
    
    return image


def apply_histogram_equalization(image):
    """
    Применить эквализацию гистограммы для улучшения контраста.
    
    Аргументы:
        image: Изображение в оттенках серого
    
    Возвращает:
        Эквализованное изображение
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    return cv2.equalizeHist(image)


def detect_face(image, scale_factor=1.2, min_neighbors=10, min_size=(50, 50)):
    """
    Детекция лиц на изображении с помощью OpenCV Haar Cascade.
    
    Аргументы:
        image: Входное изображение
        scale_factor: Параметр, указывающий, насколько уменьшается размер изображения на каждом масштабе (больше = менее чувствительно)
        min_neighbors: Параметр, указывающий, сколько соседей должен иметь каждый кандидат прямоугольник для сохранения (больше = меньше ложных срабатываний)
        min_size: Минимально возможный размер объекта (больше = меньше ложных срабатываний на маленьких объектах)
    
    Возвращает:
        Список ограничивающих рамок лиц (x, y, w, h)
    """
    # Загружаем классификатор Haar Cascade
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    # Конвертируем в оттенки серого, если нужно
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    # Детектируем лица со строгими параметрами для уменьшения ложных срабатываний
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size
    )
    
    # Сортируем лица по площади (самое большое первым) и возвращаем только самое большое лицо
    if len(faces) > 0:
        # Вычисляем площади
        areas = [(x, y, w, h) for (x, y, w, h) in faces]
        areas.sort(key=lambda rect: rect[2] * rect[3], reverse=True)
        
        # Возвращаем только самое большое лицо, чтобы избежать ложных срабатываний
        return [areas[0]]
    
    return faces


def extract_face(image, bbox, padding=0.2):
    """
    Извлечь лицо из изображения с опциональным отступом.
    
    Аргументы:
        image: Входное изображение
        bbox: Ограничивающая рамка лица (x, y, w, h)
        padding: Коэффициент отступа вокруг лица
    
    Возвращает:
        Извлеченное изображение лица
    """
    x, y, w, h = bbox
    
    # Добавляем отступ
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    
    x_start = max(0, x - pad_x)
    y_start = max(0, y - pad_y)
    x_end = min(image.shape[1], x + w + pad_x)
    y_end = min(image.shape[0], y + h + pad_y)
    
    # Извлекаем лицо
    face = image[y_start:y_end, x_start:x_end]
    
    return face
