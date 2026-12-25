import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk
from src.inference import EmotionRecognizer


class EmotionRecognitionApp:
    """Tkinter GUI application for emotion recognition."""
    
    def __init__(self, root):
        self.root = root
        self.root.title("Распознавание эмоций")
        self.root.geometry("800x600")
        
        # Model
        self.model = None
        self.current_image = None
        self.current_image_path = None
        
        # Setup UI
        self.setup_ui()
        
        # Try to load model automatically
        self.load_model()
    
    def setup_ui(self):
        """Setup the user interface."""
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # Title
        title_label = ttk.Label(
            main_frame,
            text="Распознавание эмоций на изображениях",
            font=('Arial', 16, 'bold')
        )
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 20))
        
        # Left panel - Image display
        left_panel = ttk.Frame(main_frame)
        left_panel.grid(row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 10))
        
        # Image canvas
        self.canvas = tk.Canvas(left_panel, width=400, height=400, bg='gray')
        self.canvas.grid(row=0, column=0, pady=(0, 10))
        
        # Buttons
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
        
        # Right panel - Results
        right_panel = ttk.Frame(main_frame)
        right_panel.grid(row=1, column=1, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Results label
        results_label = ttk.Label(
            right_panel,
            text="Результаты распознавания",
            font=('Arial', 14, 'bold')
        )
        results_label.grid(row=0, column=0, pady=(0, 10))
        
        # Emotion result
        self.emotion_label = ttk.Label(
            right_panel,
            text="Эмоция: -",
            font=('Arial', 12)
        )
        self.emotion_label.grid(row=1, column=0, sticky=tk.W, pady=5)
        
        # Confidence result
        self.confidence_label = ttk.Label(
            right_panel,
            text="Уверенность: -",
            font=('Arial', 12)
        )
        self.confidence_label.grid(row=2, column=0, sticky=tk.W, pady=5)
        
        # All probabilities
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
        
        # Model status
        self.model_status_label = ttk.Label(
            main_frame,
            text="Модель: не загружена",
            font=('Arial', 10),
            foreground='red'
        )
        self.model_status_label.grid(row=2, column=0, columnspan=2, pady=(10, 0))
        
        # Model type selection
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
        
        # Load model button
        self.load_model_button = ttk.Button(
            model_selection_frame,
            text="Загрузить модель (.pth)",
            command=self.load_model_dialog
        )
        self.load_model_button.grid(row=0, column=2, padx=5)
    
    def load_model(self):
        """Try to load the best model automatically."""
        model_dir = Path('models')
        best_model_path = model_dir / 'best_model.pth'
        
        if best_model_path.exists():
            try:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                # Try to load with selected model type, fallback to None to auto-detect
                model_type = self.model_type_var.get()
                try:
                    self.model = EmotionRecognizer(str(best_model_path), model_type=model_type, device=device)
                    loaded_type = model_type
                except Exception:  # noqa: BLE001
                    self.model = EmotionRecognizer(str(best_model_path), model_type=None, device=device)
                    loaded_type = self.model.model_type
                
                self.model_status_label.config(
                    text=f"Модель загружена ({device}, {loaded_type})",
                    foreground='green'
                )
                print(f"Model loaded from {best_model_path}")
            except Exception as e:
                self.model_status_label.config(
                    text=f"Ошибка загрузки модели: {e}",
                    foreground='red'
                )
                print(f"Error loading model: {e}")
    
    def load_model_dialog(self):
        """Open dialog to select model file."""
        file_path = filedialog.askopenfilename(
            title="Выберите файл модели",
            filetypes=[("PyTorch Model", "*.pth"), ("All Files", "*.*")]
        )
        
        if file_path:
            try:
                device = 'cuda' if torch.cuda.is_available() else 'cpu'
                # Try to load with selected model type, fallback to None to auto-detect
                model_type = self.model_type_var.get()
                try:
                    self.model = EmotionRecognizer(file_path, model_type=model_type, device=device)
                    loaded_type = model_type
                except Exception:  # noqa: BLE001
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
        """Load an image file."""
        file_path = filedialog.askopenfilename(
            title="Выберите изображение",
            filetypes=[
                ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
                ("All Files", "*.*")
            ]
        )
        
        if file_path:
            try:
                # Load image
                image = Image.open(file_path)
                self.current_image = np.array(image)
                self.current_image_path = file_path
                
                # Display image
                self.display_image(image)
                
                # Enable detect button
                self.detect_button.config(state=tk.NORMAL)
                
                # Clear previous results
                self.clear_results()
                
            except Exception as e:
                messagebox.showerror("Ошибка", f"Не удалось загрузить изображение: {str(e)}")
    
    def display_image(self, image):
        """Display image on canvas."""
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
        
        # Clear canvas and display image
        self.canvas.delete("all")
        
        # Center image on canvas
        x_offset = (canvas_width - new_width) // 2
        y_offset = (canvas_height - new_height) // 2
        self.canvas.create_image(x_offset, y_offset, anchor=tk.NW, image=self.photo)
    
    def detect_emotion(self):
        """Detect emotion from the loaded image."""
        if self.model is None:
            messagebox.showerror("Ошибка", "Модель не загружена!")
            return
        
        if self.current_image is None:
            messagebox.showerror("Ошибка", "Изображение не загружено!")
            return
        
        try:
            # Detect faces and predict emotions
            results = self.model.predict_with_face_detection(self.current_image)
            
            if len(results) == 0:
                messagebox.showwarning("Предупреждение", "Лица не обнаружены на изображении!")
                return
            
            # Display results for the first face
            result = results[0]
            self.display_results(result)
            
            # Draw face detection on image
            self.draw_face_detection(results)
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Ошибка при распознавании: {str(e)}")
    
    def display_results(self, result):
        """Display emotion recognition results."""
        # Display main emotion
        self.emotion_label.config(
            text=f"Эмоция: {result['emotion_ru']}"
        )
        
        # Display confidence
        self.confidence_label.config(
            text=f"Уверенность: {result['confidence']:.2f}%"
        )
        
        # Display all probabilities
        self.probabilities_text.config(state=tk.NORMAL)
        self.probabilities_text.delete(1.0, tk.END)
        
        # Sort probabilities by value
        sorted_probs = sorted(
            result['all_probabilities'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        for emotion, prob in sorted_probs:
            self.probabilities_text.insert(tk.END, f"{emotion}: {prob:.2f}%\n")
        
        self.probabilities_text.config(state=tk.DISABLED)
    
    def draw_face_detection(self, results):
        """Draw face detection boxes on the image."""
        image = self.current_image.copy()
        
        for result in results:
            x, y, w, h = result['face_bbox']
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Add emotion label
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
        
        # Display updated image
        pil_image = Image.fromarray(image)
        self.display_image(pil_image)
    
    def clear_results(self):
        """Clear previous results."""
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
