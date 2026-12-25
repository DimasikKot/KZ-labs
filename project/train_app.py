import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

import torch
from src.model import get_model
from src.train import train_model


class TrainingApp:
    """Tkinter GUI приложение для обучения моделей распознавания эмоций."""

    def __init__(self, root):
        self.root = root
        self.root.title("Обучение модели распознавания эмоций")
        self.root.geometry("900x700")

        # Поток обучения
        self.training_thread = None
        self.stop_training = False
        self.log_queue = queue.Queue()

        # Настраиваем UI
        self.setup_ui()

        # Запускаем обновление лога
        self.update_log()

    def setup_ui(self):
        """Настроить пользовательский интерфейс."""
        # Главный фрейм
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

        # Настраиваем веса сетки
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(1, weight=1)

        # Заголовок
        title_label = ttk.Label(
            main_frame, text="Настройки обучения модели", font=("Arial", 16, "bold")
        )
        title_label.grid(row=0, column=0, pady=(0, 20))

        # Фрейм настроек
        settings_frame = ttk.LabelFrame(main_frame, text="Параметры", padding="10")
        settings_frame.grid(
            row=1, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(0, 10)
        )

        # Настройки данных
        data_frame = ttk.LabelFrame(settings_frame, text="Данные", padding="10")
        data_frame.grid(
            row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10)
        )

        # Режим разделения данных
        self.data_mode_var = tk.StringVar(value="separate")
        ttk.Label(data_frame, text="Режим разделения данных:").grid(
            row=0, column=0, sticky=tk.W, pady=5
        )

        mode_frame = ttk.Frame(data_frame)
        mode_frame.grid(row=0, column=1, columnspan=2, sticky=tk.W, padx=5, pady=5)

        ttk.Radiobutton(
            mode_frame,
            text="Две папки (train/test)",
            variable=self.data_mode_var,
            value="separate",
            command=self.toggle_data_mode,
        ).grid(row=0, column=0, padx=5)

        ttk.Radiobutton(
            mode_frame,
            text="Одна папка с % разделением",
            variable=self.data_mode_var,
            value="percentage",
            command=self.toggle_data_mode,
        ).grid(row=0, column=1, padx=5)

        # Режим отдельных директорий
        self.separate_dirs_frame = ttk.Frame(data_frame)
        self.separate_dirs_frame.grid(
            row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5
        )

        ttk.Label(self.separate_dirs_frame, text="Папка train:").grid(
            row=0, column=0, sticky=tk.W, pady=5
        )
        self.train_dir_var = tk.StringVar(value="project/data/train")
        train_dir_entry = ttk.Entry(
            self.separate_dirs_frame, textvariable=self.train_dir_var, width=40
        )
        train_dir_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=5, pady=5)
        ttk.Button(
            self.separate_dirs_frame, text="Обзор...", command=self.browse_train_dir
        ).grid(row=0, column=2, padx=5, pady=5)

        ttk.Label(self.separate_dirs_frame, text="Папка test:").grid(
            row=1, column=0, sticky=tk.W, pady=5
        )
        self.test_dir_var = tk.StringVar(value="project/data/test")
        test_dir_entry = ttk.Entry(
            self.separate_dirs_frame, textvariable=self.test_dir_var, width=40
        )
        test_dir_entry.grid(row=1, column=1, sticky=(tk.W, tk.E), padx=5, pady=5)
        ttk.Button(
            self.separate_dirs_frame, text="Обзор...", command=self.browse_test_dir
        ).grid(row=1, column=2, padx=5, pady=5)

        # Режим процентного разделения
        self.percentage_frame = ttk.Frame(data_frame)
        # Не отображать изначально, будет показан в зависимости от режима

        ttk.Label(self.percentage_frame, text="Папка с датасетом:").grid(
            row=0, column=0, sticky=tk.W, pady=5
        )
        self.data_dir_var = tk.StringVar(value="project/data")
        data_dir_entry = ttk.Entry(
            self.percentage_frame, textvariable=self.data_dir_var, width=40
        )
        data_dir_entry.grid(row=0, column=1, sticky=(tk.W, tk.E), padx=5, pady=5)
        ttk.Button(
            self.percentage_frame, text="Обзор...", command=self.browse_data_dir
        ).grid(row=0, column=2, padx=5, pady=5)

        ttk.Label(self.percentage_frame, text="Размер тестовой выборки (%):").grid(
            row=1, column=0, sticky=tk.W, pady=5
        )
        self.test_split_var = tk.StringVar(value="20")
        ttk.Entry(
            self.percentage_frame, textvariable=self.test_split_var, width=10
        ).grid(row=1, column=1, sticky=tk.W, padx=5, pady=5)

        # Инициализация в режиме процента
        self.toggle_data_mode()

        # Настройки модели
        model_frame = ttk.LabelFrame(settings_frame, text="Модель", padding="10")
        model_frame.grid(
            row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10)
        )

        # Выбор модели
        ttk.Label(model_frame, text="Архитектура модели:").grid(
            row=0, column=0, sticky=tk.W, pady=5
        )
        self.model_type_var = tk.StringVar(value="standard")
        model_combo = ttk.Combobox(
            model_frame,
            textvariable=self.model_type_var,
            values=[
                "standard",
                "lite",
                "resnet18",
                "resnet34",
                "resnet50",
                "efficientnet_b0",
                "efficientnet_b1",
                "efficientnet_b2",
            ],
            state="readonly",
            width=20,
        )
        model_combo.grid(row=0, column=1, sticky=tk.W, padx=5, pady=5)

        # Dropout
        ttk.Label(model_frame, text="Dropout:").grid(
            row=1, column=0, sticky=tk.W, pady=5
        )
        self.dropout_var = tk.StringVar(value="0.5")
        ttk.Entry(model_frame, textvariable=self.dropout_var, width=10).grid(
            row=1, column=1, sticky=tk.W, padx=5, pady=5
        )

        # Гиперпараметры
        hyper_frame = ttk.LabelFrame(
            settings_frame, text="Гиперпараметры", padding="10"
        )
        hyper_frame.grid(
            row=2, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=(0, 10)
        )

        # Эпохи
        ttk.Label(hyper_frame, text="Количество эпох:").grid(
            row=0, column=0, sticky=tk.W, pady=5
        )
        self.epochs_var = tk.StringVar(value="50")
        ttk.Entry(hyper_frame, textvariable=self.epochs_var, width=10).grid(
            row=0, column=1, sticky=tk.W, padx=5, pady=5
        )

        # Размер батча
        ttk.Label(hyper_frame, text="Размер батча:").grid(
            row=0, column=2, sticky=tk.W, pady=5
        )
        self.batch_size_var = tk.StringVar(value="32")
        ttk.Entry(hyper_frame, textvariable=self.batch_size_var, width=10).grid(
            row=0, column=3, sticky=tk.W, padx=5, pady=5
        )

        # Скорость обучения
        ttk.Label(hyper_frame, text="Скорость обучения:").grid(
            row=1, column=0, sticky=tk.W, pady=5
        )
        self.lr_var = tk.StringVar(value="0.001")
        ttk.Entry(hyper_frame, textvariable=self.lr_var, width=10).grid(
            row=1, column=1, sticky=tk.W, padx=5, pady=5
        )

        # Количество воркеров
        ttk.Label(hyper_frame, text="Воркеры:").grid(
            row=1, column=2, sticky=tk.W, pady=5
        )
        self.workers_var = tk.StringVar(value="2")  # Уменьшено для совместимости
        ttk.Entry(hyper_frame, textvariable=self.workers_var, width=10).grid(
            row=1, column=3, sticky=tk.W, padx=5, pady=5
        )

        # Устройство
        ttk.Label(hyper_frame, text="Устройство:").grid(
            row=2, column=0, sticky=tk.W, pady=5
        )
        self.device_var = tk.StringVar(
            value="cuda" if torch.cuda.is_available() else "cpu"
        )
        device_combo = ttk.Combobox(
            hyper_frame,
            textvariable=self.device_var,
            values=["cuda", "cpu"],
            state="readonly",
            width=10,
        )
        device_combo.grid(row=2, column=1, sticky=tk.W, padx=5, pady=5)

        # Директория для сохранения
        ttk.Label(hyper_frame, text="Папка для сохранения:").grid(
            row=2, column=2, sticky=tk.W, pady=5
        )
        self.save_dir_var = tk.StringVar(value="models")
        save_dir_entry = ttk.Entry(
            hyper_frame, textvariable=self.save_dir_var, width=20
        )
        save_dir_entry.grid(row=2, column=3, sticky=(tk.W, tk.E), padx=5, pady=5)
        ttk.Button(hyper_frame, text="Обзор...", command=self.browse_save_dir).grid(
            row=2, column=4, padx=5, pady=5
        )

        # TensorBoard
        self.use_tensorboard_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            hyper_frame,
            text="Использовать TensorBoard",
            variable=self.use_tensorboard_var,
        ).grid(row=3, column=0, columnspan=2, sticky=tk.W, pady=5)

        # Кнопки
        button_frame = ttk.Frame(settings_frame)
        button_frame.grid(row=3, column=0, columnspan=2, pady=10)

        self.start_button = ttk.Button(
            button_frame, text="Начать обучение", command=self.start_training, width=20
        )
        self.start_button.grid(row=0, column=0, padx=5)

        self.stop_button = ttk.Button(
            button_frame,
            text="Остановить",
            command=self.stop_training_fn,
            state=tk.DISABLED,
            width=15,
        )
        self.stop_button.grid(row=0, column=1, padx=5)

        # Фрейм лога
        log_frame = ttk.LabelFrame(main_frame, text="Лог обучения", padding="10")
        log_frame.grid(row=2, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        main_frame.rowconfigure(2, weight=1)

        self.log_text = scrolledtext.ScrolledText(
            log_frame, height=15, state=tk.DISABLED
        )
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

    def browse_data_dir(self):
        """Выбрать папку с датасетом."""
        directory = filedialog.askdirectory(title="Выберите папку с датасетом")
        if directory:
            self.data_dir_var.set(directory)

    def browse_train_dir(self):
        """Выбрать папку с тренировочными данными."""
        directory = filedialog.askdirectory(
            title="Выберите папку с тренировочными данными"
        )
        if directory:
            self.train_dir_var.set(directory)

    def browse_test_dir(self):
        """Выбрать папку с тестовыми данными."""
        directory = filedialog.askdirectory(title="Выберите папку с тестовыми данными")
        if directory:
            self.test_dir_var.set(directory)

    def browse_save_dir(self):
        """Выбрать папку для сохранения моделей."""
        directory = filedialog.askdirectory(
            title="Выберите папку для сохранения моделей"
        )
        if directory:
            self.save_dir_var.set(directory)

    def toggle_data_mode(self):
        """Переключение между режимами отдельных папок и процентного разделения."""
        mode = self.data_mode_var.get()

        if mode == "separate":
            self.separate_dirs_frame.grid(
                row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5
            )
            self.percentage_frame.grid_forget()
        else:
            self.separate_dirs_frame.grid_forget()
            self.percentage_frame.grid(
                row=1, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5
            )

    def log(self, message):
        """Добавить сообщение в лог."""
        self.log_queue.put(message)

    def update_log(self):
        """Обновить лог из очереди."""
        try:
            while True:
                message = self.log_queue.get_nowait()
                self.log_text.config(state=tk.NORMAL)
                self.log_text.insert(tk.END, message + "\n")
                self.log_text.see(tk.END)
                self.log_text.config(state=tk.DISABLED)
        except queue.Empty:
            pass

        self.root.after(100, self.update_log)

    def start_training(self):
        """Начать обучение в отдельном потоке."""
        # Проверить вводимые данные
        try:
            data_mode = self.data_mode_var.get()
            model_type = self.model_type_var.get()
            dropout = float(self.dropout_var.get())
            epochs = int(self.epochs_var.get())
            batch_size = int(self.batch_size_var.get())
            lr = float(self.lr_var.get())
            workers = int(self.workers_var.get())
            device = self.device_var.get()
            save_dir = self.save_dir_var.get()
            use_tensorboard = self.use_tensorboard_var.get()

            # Проверить в зависимости от режима данных
            if data_mode == "separate":
                train_dir = self.train_dir_var.get()
                test_dir = self.test_dir_var.get()

                if not Path(train_dir).exists():
                    messagebox.showerror(
                        "Ошибка",
                        f"Папка с тренировочными данными не существует: {train_dir}",
                    )
                    return

                if not Path(test_dir).exists():
                    messagebox.showerror(
                        "Ошибка", f"Папка с тестовыми данными не существует: {test_dir}"
                    )
                    return
            else:
                data_dir = self.data_dir_var.get()
                test_split = (
                    float(self.test_split_var.get()) / 100
                )  # Преобразовать процент в дробь

                if not Path(data_dir).exists():
                    messagebox.showerror(
                        "Ошибка", f"Папка с датасетом не существует: {data_dir}"
                    )
                    return

                if test_split < 0 or test_split > 1:
                    messagebox.showerror(
                        "Ошибка", "Размер тестовой выборки должен быть от 0 до 100"
                    )
                    return

            if epochs <= 0:
                messagebox.showerror(
                    "Ошибка", "Количество эпох должно быть положительным"
                )
                return

            if batch_size <= 0:
                messagebox.showerror("Ошибка", "Размер батча должен быть положительным")
                return

            if lr <= 0:
                messagebox.showerror(
                    "Ошибка", "Скорость обучения должна быть положительной"
                )
                return

        except ValueError as e:
            messagebox.showerror("Ошибка", f"Неверный формат ввода: {e}")
            return

        # Отключить кнопку старта, включить кнопку остановки
        self.start_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self.stop_training = False

        # Очистить лог
        self.log_text.config(state=tk.NORMAL)
        self.log_text.delete(1.0, tk.END)
        self.log_text.config(state=tk.DISABLED)

        # Запустить поток обучения
        if data_mode == "separate":
            self.training_thread = threading.Thread(
                target=self.run_training_separate,
                args=(
                    train_dir,
                    test_dir,
                    model_type,
                    dropout,
                    epochs,
                    batch_size,
                    lr,
                    workers,
                    device,
                    save_dir,
                    use_tensorboard,
                ),
            )
        else:
            self.training_thread = threading.Thread(
                target=self.run_training_percentage,
                args=(
                    data_dir,
                    test_split,
                    model_type,
                    dropout,
                    epochs,
                    batch_size,
                    lr,
                    workers,
                    device,
                    save_dir,
                    use_tensorboard,
                ),
            )
        self.training_thread.daemon = True
        self.training_thread.start()

    def run_training_separate(
        self,
        train_dir,
        test_dir,
        model_type,
        dropout,
        epochs,
        batch_size,
        lr,
        workers,
        device,
        save_dir,
        use_tensorboard,
    ):
        """Запустить обучение в фоновом потоке с отдельными директориями."""
        try:
            self.log("Запускаем обучение...")
            self.log(f"Директория обучения: {train_dir}")
            self.log(f"Директория тестирования: {test_dir}")
            self.log(f"Модель: {model_type}")
            self.log(f"Эпохи: {epochs}")
            self.log(f"Размер батча: {batch_size}")
            self.log(f"Скорость обучения: {lr}")
            self.log(f"Устройство: {device}")
            self.log("-" * 50)

            # Получить загрузчики данных
            self.log("Загрузка данных...")
            from src.data_loader import get_data_loaders_from_separate_dirs

            train_loader, test_loader = get_data_loaders_from_separate_dirs(
                train_dir=train_dir,
                test_dir=test_dir,
                batch_size=batch_size,
                num_workers=workers,
            )

            # Создать модель
            self.log("Создание модели...")
            model = get_model(model_type=model_type, num_classes=7, dropout=dropout)

            # Обучить модель
            self.log("Начало обучения...")
            history = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=test_loader,
                num_epochs=epochs,
                learning_rate=lr,
                device=device,
                save_dir=save_dir,
                use_tensorboard=use_tensorboard,
                log_callback=self.log,
                model_type=model_type,
            )

            self.log("-" * 50)
            self.log("Обучение завершено успешно!")
            self.log(f"Лучшая точность: {max(history['val_acc']):.2f}%")

        except Exception as e:  # noqa: BLE001
            self.log(f"Ошибка: {e}")
            import traceback

            self.log(traceback.format_exc())

        finally:
            # Включить кнопку старта, отключить кнопку остановки
            self.root.after(0, lambda: self.start_button.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.stop_button.config(state=tk.DISABLED))

    def run_training_percentage(
        self,
        data_dir,
        test_split,
        model_type,
        dropout,
        epochs,
        batch_size,
        lr,
        workers,
        device,
        save_dir,
        use_tensorboard,
    ):
        """Запустить обучение в фоновом потоке с процентным разделением."""
        try:
            self.log("Запускаем обучение...")
            self.log(f"Датасет: {data_dir}")
            self.log(f"Размер тестовой выборки: {test_split * 100:.1f}%")
            self.log(f"Модель: {model_type}")
            self.log(f"Эпохи: {epochs}")
            self.log(f"Размер батча: {batch_size}")
            self.log(f"Скорость обучения: {lr}")
            self.log(f"Устройство: {device}")
            self.log("-" * 50)

            # Получить загрузчики данных
            self.log("Загрузка данных...")
            from src.data_loader import get_data_loaders_single_dir_split

            train_loader, test_loader = get_data_loaders_single_dir_split(
                data_dir=data_dir,
                test_split=test_split,
                batch_size=batch_size,
                num_workers=workers,
            )

            # Создать модель
            self.log("Создание модели...")
            model = get_model(model_type=model_type, num_classes=7, dropout=dropout)

            # Обучить модель
            self.log("Начало обучения...")
            history = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=test_loader,
                num_epochs=epochs,
                learning_rate=lr,
                device=device,
                save_dir=save_dir,
                use_tensorboard=use_tensorboard,
                log_callback=self.log,
                model_type=model_type,
            )

            self.log("-" * 50)
            self.log("Обучение завершено успешно!")
            self.log(f"Лучшая точность: {max(history['val_acc']):.2f}%")

        except Exception as e:  # noqa: BLE001
            self.log(f"Ошибка: {e}")
            import traceback

            self.log(traceback.format_exc())

        finally:
            # Включить кнопку старта, отключить кнопку остановки
            self.root.after(0, lambda: self.start_button.config(state=tk.NORMAL))
            self.root.after(0, lambda: self.stop_button.config(state=tk.DISABLED))

    def stop_training_fn(self):
        """Остановить обучение."""
        self.stop_training = True
        self.log("Остановка обучения...")


def main():
    root = tk.Tk()
    TrainingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
