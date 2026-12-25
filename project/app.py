import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk
from src.inference import EmotionRecognizer


class EmotionRecognitionApp:
    """Tkinter GUI приложение для распознавания эмоций."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Распознавание эмоций")
        self.root.geometry("800x600")
        
        # Модель
        self.model = None
        self.current_image = None
        self.current_image_path = None
        
        # Настраиваем UI
        self.setup_ui()
        
        # Пробуем автоматически загрузить модель
        self.load_model()
    
    def setup_ui(self):
        """Настроить пользовательский интерфейс."""
        # Главный фрейм
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Настраиваем веса сетки
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Заголовок
        title_label = ttk.Label(
            main_frame,
            text="Распознавание эмоций на изображениях",
            font=('Arial', 16, 'bold')
        )
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Левая панель - Отображение изображения
        left_panel = ttk.Frame(main_frame)
        left_panel.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Холст для изображения
        self.canvas = tk.Canvas(left_panel, width=400, height=400, bg='gray')
        self.canvas.grid(row=0, column=0, pady=(0, 10))
        
        # Кнопки
        button_frame = ttk.Frame(left_panel)
        button_frame.grid(row=1, column=0)
        
        self.load_button = ttk.Button(
            button_frame,
            text="Загрузить изображение",
            command=self.load_image
        )
        self.load_button.grid(row=0, column=0, padx=5)
        
        self.detect_button = ttk.Button(
            button_frame,
            text="Распознать эмоцию",
            command=self.detect_emotion,
            state=tk.DISABLED
        )
        self.detect_button.grid(row=0, column=1, padx=5)
        
        # Правая панель - Результаты
        right_panel = ttk.Frame(main_frame)
        right_panel.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Метка результатов
        results_label = ttk.Label(
            right_panel,
            text="Результаты распознавания",
            font=('Arial', 14, 'bold')
        )
        results_label.grid(row=0, column=0, pady=(0, 10))
        
        # Результат эмоции
        self.emotion_label = ttk.Label(
            right_panel,
            text="Эмоция: -",
            font=('Arial', 12)
        )
        self.emotion_label.grid(row=1, column=0, sticky=tk.W, pady=5)
        
        # Результат уверенности
        self.confidence_label = ttk.Label(
            right_panel,
            text="Уверенность: -",
            font=('Arial', 12)
        )
        self.confidence_label.grid(row=2, column=0, sticky=tk.W, pady=5)
        
        # Все вероятности
        ttk.Label(
            right_panel,
            text="Все варианты:",
            font=('Arial', 12, 'bold')
        ).grid(row=3, column=0, sticky=tk.W, pady=(20, 5))
        
        self.probabilities_text = tk.Text(
            right_panel,
            width=40,
            height=15,
            state=tk.DISABLED
        )
        self.probabilities_text.grid(row=4, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Статус модели
        self.model_status_label = ttk.Label(
            main_frame,
            text="Модель: не загружена",
            font=('Arial', 10),
            foreground='red'
        )
        self.model_status_label.grid(row=2, column=0, columnspan=2, pady=(10, 0))
        
        # Выбор типа модели
        model_selection_frame = ttk.Frame(main_frame)
        model_selection_frame.grid(row=3, column=0, columnspan=2, pady=5)
        
        ttk.Label(model_selection_frame, text="Тип модели:").grid(row=0, column=0, padx=5)
        self.model_type_var = tk.StringVar(value='standard')
        model_type_combo = ttk.Combobox(
            model_selection_frame,
            textvariable=self.model_type_var,
            values=['standard', 'lite', 'resnet18', 'resnet34', 'resnet50', 
                   'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2'],
            state='readonly',
            width=15
        )
        model_type_combo.grid(row=0, column=1, padx=5)
        
        # Кнопка загрузки модели
        self.load_model_button = ttk.Button(
            model_selection_frame,
            text="Загрузить модель (.pth)",
            command=self.load_model_dialog
        )
        self.load_model_button.grid(row=0, column=2, padx=5)
    
    def load_model(self):
        """Попытка автоматически загрузить лучшую модель."""
        model_dir = Path('models')
        best_model_path = model_dir / 'best_model.pth'
        
        if best_model_path.exists():
            try:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                # Всегда используем None для автодетекта типа модели из чекпоинта
                self.model = EmotionRecognizer(str(best_model_path), model_type=None, device=device)
                loaded_type = self.model.model_type
                
                self.model_status_label.config(
                    text=f"Модель загружена ({device}, {loaded_type})",
                    foreground='green'
                )
                print(f"Модель загружена из {best_model_path}")
            except Exception as e:
                self.model_status_label.config(
                    text=f"Ошибка загрузки модели: {e}",
                    foreground='red'
                )
                print(f"Ошибка загрузки модели: {e}")
    
    def load_model_dialog(self):
        """Открыть диалог для выбора файла модели."""
        file_path = filedialog.askopenfilename(
            title="Выберите файл модели",
            filetypes=[("PyTorch Model", "*.pth"), ("All Files", "*.*")]
        )
        
        if file_path:
            try:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                # Всегда используем None для автодетекта типа модели из чекпоинта
                self.model = EmotionRecognizer(file_path, model_type=None, device=device)
                loaded_type = self.model.model_type
                
                self.model_status_label.config(
                    text=f"Модель загружена ({device}, {loaded_type})",
                    foreground='green'
                )
                messagebox.showinfo("Успех", "Модель успешно загружена!")
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось загрузить модель: {e}")
    
    def load_image(self):
        """Загрузить файл изображения."""
        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
                ("All Files", "*.*")
            ]
        )
        
        if file_path:
            try:
                # Загружаем изображение
                image = Image.open(file_path)
                self.current_image = np.array(image)
                self.current_image_path = file_path
                
                # Отображаем изображение
                self.display_image(image)
                
                # Включаем кнопку распознавания
                self.detect_button.config(state=tk.NORMAL)
                
                # Очищаем предыдущие результаты
                self.clear_results()
                
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось загрузить изображение: {e}")
    
    def display_image(self, image):
        """Отобразить изображение на холсте."""
        # Resize image to fit canvas
        canvas_width = 400
        canvas_height = 400
        
        # Calculate aspect ratio
        img_width, img_height = image.size
        aspect_ratio = img_width / img_height
        
        if aspect_ratio > 1:
            new_width = canvas_width
            new_height = int(canvas_width / aspect_ratio)
        else:
            new_height = canvas_height
            new_width = int(canvas_height * aspect_ratio)
        
        # Resize image
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Convert to PhotoImage
        self.photo = ImageTk.PhotoImage(image)
        
        # Очищаем холст и отображаем изображение
        self.canvas.delete("all")
        
        # Центрируем изображение на холсте
        x_offset = (canvas_width - new_width) // 2
        y_offset = (canvas_height - new_height) // 2
        self.canvas.create_image(x_offset, y_offset, anchor=tk.NW, image=self.photo)
    
    def detect_emotion(self):
        """Распознать эмоцию на загруженном изображении."""
        if self.model is None:
            messagebox.showerror("Ошибка", "Модель не загружена!")
            return
        
        if self.current_image is None:
            messagebox.showerror("Ошибка", "Изображение не загружено!")
            return
        
        try:
            # Детектируем лица и предсказываем эмоции
            results = self.model.predict_with_face_detection(self.current_image)
            
            if len(results) == 0:
                messagebox.showwarning("Предупреждение", "Лица не обнаружены на изображении!")
                return
            
            # Отображаем результаты для первого лица
            result = results[0]
            self.display_results(result)
            
            # Рисуем детекцию лиц на изображении
            self.draw_face_detection(results)
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка при распознавании: {e}")
    
    def display_results(self, result):
        """Отобразить результаты распознавания эмоций."""
        # Отображаем основную эмоцию
        self.emotion_label.config(
            text=f"Эмоция: {result['emotion_ru']}"
        )
        
        # Отображаем уверенность
        self.confidence_label.config(
            text=f"Уверенность: {result['confidence']:.2f}%"
        )
        
        # Отображаем все вероятности
        self.probabilities_text.config(state=tk.NORMAL)
        self.probabilities_text.delete(1.0, tk.END)
        
        # Сортируем вероятности по значению
        sorted_probs = sorted(
            result['all_probabilities'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        for emotion, prob in sorted_probs:
            self.probabilities_text.insert(tk.END, f"{emotion}: {prob:.2f}%\n")
        
        self.probabilities_text.config(state=tk.DISABLED)
    
    def draw_face_detection(self, results):
        """Нарисовать рамки детекции лиц на изображении."""
        image = self.current_image.copy()
        
        for result in results:
            x, y, w, h = result['face_bbox']
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Добавляем метку эмоции
            emotion = result['emotion_ru']
            confidence = result['confidence']
            label = f"{emotion} ({confidence:.1f}%)"
            
            cv2.putText(
                image,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )
        
        # Отображаем обновленное изображение
        pil_image = Image.fromarray(image)
        self.display_image(pil_image)
    
    def clear_results(self):
        """Очистить предыдущие результаты."""
        self.emotion_label.config(text="Эмоция: -")
        self.confidence_label.config(text="Уверенность: -")
        self.probabilities_text.config(state=tk.NORMAL)
        self.probabilities_text.delete(1.0, tk.END)
        self.probabilities_text.config(state=tk.DISABLED)


def main():
    root = tk.Tk()
    app = EmotionRecognitionApp(root)
    root.mainloop()


if __name__ == '__main__':
    main()
