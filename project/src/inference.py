import cv2
import numpy as np
import torch
from PIL import Image

from .model import get_model
from .preprocessing import detect_face, extract_face, preprocess_face


class EmotionRecognizer:
    """Класс для распознавания эмоций при инференсе."""
    
    EMOTIONS = {
        0: 'angry',
        1: 'disgust',
        2: 'fear',
        3: 'happy',
        4: 'sad',
        5: 'surprise',
        6: 'neutral'
    }
    
    EMOTIONS_RU = {
        0: 'Злость',
        1: 'Отвращение',
        2: 'Страх',
        3: 'Радость',
        4: 'Грусть',
        5: 'Удивление',
        6: 'Спокойствие'
    }
    
    def __init__(self, model_path, model_type=None, device='cpu'):
        """
        Аргументы:
            model_path: Путь к чекпоинту обученной модели
            model_type: Тип модели для загрузки ('standard', 'lite', 'resnet18' и т.д.)
                       Если None, будет попытка загрузить из чекпоинта
            device: Устройство для инференса ('cpu' или 'cuda')
        """
        self.device = device
        self.model_type = model_type
        self.model = self._load_model(model_path)
        
    def _load_model(self, model_path):
        """Загрузить обученную модель."""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Попытка получить model_type из чекпоинта, если не указан
        if self.model_type is None:
            self.model_type = checkpoint.get('model_type', 'standard')
        
        # Попытка загрузить с указанным model_type, в случае ошибки - автодетект
        try:
            model = get_model(model_type=self.model_type, num_classes=7)
            model.load_state_dict(checkpoint['model_state_dict'])
        except RuntimeError:
            # Если загрузка не удалась, пытаемся автоматически определить тип модели из state_dict
            state_dict = checkpoint['model_state_dict']
            
            # Проверяем специфичные ключи для идентификации типа модели
            if 'conv6.weight' in state_dict:
                # Стандартная модель имеет conv6
                self.model_type = 'standard'
            elif 'conv5.weight' in state_dict and 'fc3.weight' in state_dict:
                # Lite модель имеет conv5 и fc3
                self.model_type = 'lite'
            elif 'backbone.fc.1.weight' in state_dict:
                # ResNet модель
                if 'resnet50' in checkpoint.get('model_type', ''):
                    self.model_type = 'resnet50'
                elif 'resnet34' in checkpoint.get('model_type', ''):
                    self.model_type = 'resnet34'
                else:
                    self.model_type = 'resnet18'
            elif 'backbone.classifier.1.weight' in state_dict:
                # EfficientNet модель
                if 'efficientnet_b2' in checkpoint.get('model_type', ''):
                    self.model_type = 'efficientnet_b2'
                elif 'efficientnet_b1' in checkpoint.get('model_type', ''):
                    self.model_type = 'efficientnet_b1'
                else:
                    self.model_type = 'efficientnet_b0'
            else:
                # По умолчанию standard
                self.model_type = 'standard'
            
            print(f"Автоматически определен тип модели: {self.model_type}")
            model = get_model(model_type=self.model_type, num_classes=7)
            model.load_state_dict(checkpoint['model_state_dict'])
        
        model = model.to(self.device)
        model.eval()
        return model
    
    def predict(self, image):
        """
        Предсказать эмоцию по изображению лица.
        
        Аргументы:
            image: Входное изображение (numpy array или PIL Image)
        
        Возвращает:
            Словарь с предсказанной эмоцией и оценками уверенности
        """
        # Предобработка изображения
        input_tensor = preprocess_face(image).unsqueeze(0).to(self.device)
        
        # Запуск инференса
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        # Получаем результаты
        predicted_idx = predicted.item()
        confidence_value = confidence.item()
        
        # Получаем все вероятности
        all_probs = probabilities.cpu().numpy()[0]
        
        # Создаем словарь результатов
        result = {
            'emotion': self.EMOTIONS[predicted_idx],
            'emotion_ru': self.EMOTIONS_RU[predicted_idx],
            'emotion_idx': predicted_idx,
            'confidence': confidence_value * 100,
            'all_probabilities': {
                self.EMOTIONS_RU[i]: all_probs[i] * 100
                for i in range(len(all_probs))
            }
        }
        
        return result
    
    def predict_from_image_path(self, image_path):
        """
        Предсказать эмоцию из файла изображения.
        
        Аргументы:
            image_path: Путь к файлу изображения
        
        Возвращает:
            Словарь с предсказанной эмоцией и оценками уверенности
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Не удалось загрузить изображение из {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.predict(image)
    
    def predict_with_face_detection(self, image):
        """
        Детекция лиц и предсказание эмоций для каждого лица.
        
        Аргументы:
            image: Входное изображение (numpy array или PIL Image)
        
        Возвращает:
            Список словарей с ограничивающей рамкой лица и предсказанием эмоции
        """
        # Конвертируем в numpy array, если это PIL Image
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Конвертируем в BGR для OpenCV
        if len(image.shape) == 3:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image
        
        # Детектируем лица
        faces = detect_face(image_bgr)
        
        # Если лица не обнаружены, используем всё изображение как лицо (для датасетов типа FER2013)
        if len(faces) == 0:
            print("Лицо не обнаружено, используем всё изображение")
            height, width = image.shape[:2]
            faces = [(0, 0, width, height)]
        
        results = []
        for face in faces:
            # Извлекаем лицо
            face_image = extract_face(image, face)
            
            # Предсказываем эмоцию
            prediction = self.predict(face_image)
            
            # Добавляем ограничивающую рамку лица в результат
            prediction['face_bbox'] = face
            results.append(prediction)
        
        return results
    
    def predict_from_image_path_with_detection(self, image_path):
        """
        Детекция лиц и предсказание эмоций из файла изображения.
        
        Аргументы:
            image_path: Путь к файлу изображения
        
        Возвращает:
            Список словарей с ограничивающей рамкой лица и предсказанием эмоции
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Не удалось загрузить изображение из {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.predict_with_face_detection(image)
