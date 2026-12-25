"""
Скрипт для сравнительного обучения моделей с разными гиперпараметрами.
Каждая модель обучается с различными комбинациями гиперпараметров и сохраняется
с информативным именем, содержащим метаданные обучения.
"""

import os
import re

import torch
from src.data_loader import get_data_loaders_from_separate_dirs
from src.model import get_model
from src.train import train_model, validate
from torch import nn


def log_message(message):
    """Вывод сообщения в консоль."""
    print(message)


def model_exists(model_type, epochs, batch_size, learning_rate, dropout, save_dir):
    """
    Проверить, существует ли уже обученная модель с такими же параметрами.

    Возвращает:
        tuple: (exists: bool, test_acc: float or None, filename: str or None)
    """
    # Формируем паттерн для поиска файлов с такими же параметрами
    # Формат: FER2013_{model}_epochs{E}_batch{B}_lr{LR}_dropout{D}_acc{A}.pth
    pattern = f"FER2013_{model_type}_epochs{epochs}_batch{batch_size}_lr{learning_rate}_dropout{dropout}_acc.*\\.pth"

    if not os.path.exists(save_dir):
        return False, None, None

    for filename in os.listdir(save_dir):
        if re.match(pattern, filename):
            # Извлекаем точность из имени файла
            match = re.search(r"acc([\d.]+)\.pth", filename)
            if match:
                test_acc = float(match.group(1))
                return True, test_acc, filename

    return False, None, None


def train_single_model(
    model_type,
    train_dir,
    test_dir,
    epochs,
    batch_size,
    learning_rate,
    dropout,
    device,
    save_dir,
):
    """
    Обучить одну модель с заданными гиперпараметрами.

    Возвращает:
        test_accuracy: Точность на тестовой выборке
    """
    print(f"\n{'=' * 70}")
    print(f"Обучение модели: {model_type}")
    print(
        f"Эпохи: {epochs}, Батч: {batch_size}, LR: {learning_rate}, Dropout: {dropout}"
    )
    print(f"{'=' * 70}\n")

    # Получаем загрузчики данных
    train_loader, test_loader = get_data_loaders_from_separate_dirs(
        train_dir=train_dir,
        test_dir=test_dir,
        batch_size=batch_size,
        num_workers=2,
    )

    # Создаем модель
    model = get_model(model_type=model_type, num_classes=7, dropout=dropout)

    # Обучаем модель (временная директория для логов)
    temp_save_dir = os.path.join(save_dir, "temp_training")
    os.makedirs(temp_save_dir, exist_ok=True)

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=epochs,
        learning_rate=learning_rate,
        device=device,
        save_dir=temp_save_dir,
        use_tensorboard=False,
        log_callback=log_message,
        model_type=model_type,
        compute_final_metrics=True,
    )

    # Получаем лучшую точность
    best_val_acc = max(history["val_acc"])

    # Вычисляем точность на тестовой выборке с загруженной лучшей моделью
    best_model_path = os.path.join(temp_save_dir, "best_model.pth")
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

        criterion = nn.CrossEntropyLoss()
        _, test_acc, _ = validate(
            model,
            test_loader,
            criterion,
            device,
            log_message,
            should_compute_metrics=True,
        )
    else:
        test_acc = best_val_acc

    # Формируем имя файла с метаданными
    # Формат: FER2013_{model}_epochs{E}_batch{B}_lr{LR}_dropout{D}_acc{A}.pth
    filename = f"FER2013_{model_type}_epochs{epochs}_batch{batch_size}_lr{learning_rate}_dropout{dropout}_acc{test_acc:.2f}.pth"

    # Сохраняем модель с информативным именем
    final_path = os.path.join(save_dir, filename)
    torch.save(
        {
            "epoch": epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": checkpoint.get("optimizer_state_dict"),
            "val_acc": test_acc,
            "val_loss": history["val_loss"][-1],
            "model_type": model_type,
            "model_class": model.__class__.__name__,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "dropout": dropout,
            "history": history,
        },
        final_path,
    )

    print(f"\nМодель сохранена: {filename}")
    print(f"Точность на тестовой выборке: {test_acc:.2f}%")

    # Удаляем временную директорию
    import shutil

    shutil.rmtree(temp_save_dir, ignore_errors=True)

    return test_acc


def main():
    """Главная функция для запуска сравнительного обучения."""

    # Параметры датасета
    train_dir = r"C:\Syncthink\WORK\KZ labs\project\data\train"
    test_dir = r"C:\Syncthink\WORK\KZ labs\project\data\test"
    save_dir = r"C:\Syncthink\WORK\KZ labs\models\compare"

    # Создаем директорию для сохранения
    os.makedirs(save_dir, exist_ok=True)

    # Устройство
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Используем устройство: {device}\n")

    # Список моделей для обучения
    # model_types = ["standard", "lite", "resnet18", "efficientnet_b0"]
    model_types = ["standard", "lite", "efficientnet_b1"]

    # Количество эпох
    epochs = 15

    # Разные комбинации гиперпараметров
    hyperparameter_configs = [
        # batch_size, learning_rate, dropout
        (64, 0.001, 0.4),
        # (64, 0.001, 0.7),
        # (64, 0.001, 0.5),
        # (32, 0.01, 0.5),
        # (32, 0.001, 0.5),
        # (32, 0.001, 0.3),
        # (32, 0.0001, 0.5),
        # (16, 0.001, 0.5),
        # (16, 0.0001, 0.3),
    ]

    # Результаты обучения
    results = []

    print(f"\n{'=' * 70}")
    print("СРАВНИТЕЛЬНОЕ ОБУЧЕНИЕ МОДЕЛЕЙ")
    print(f"{'=' * 70}")
    print("Датасет: FER2013")
    print(f"Train: {train_dir}")
    print(f"Test: {test_dir}")
    print(f"Эпохи: {epochs}")
    print(f"Модели: {', '.join(model_types)}")
    print(f"Количество конфигураций: {len(hyperparameter_configs)}")
    print(f"Всего обучений: {len(model_types) * len(hyperparameter_configs)}")
    print(f"{'=' * 70}\n")

    # Обучаем каждую модель с каждой конфигурацией
    for model_type in model_types:
        for batch_size, learning_rate, dropout in hyperparameter_configs:
            # Проверяем, существует ли уже модель с такими параметрами
            exists, test_acc, filename = model_exists(
                model_type, epochs, batch_size, learning_rate, dropout, save_dir
            )

            if exists:
                print(f"\n{'=' * 70}")
                print("ПРОПУСК: Модель уже существует")
                print(f"Модель: {model_type}")
                print(
                    f"Эпохи: {epochs}, Батч: {batch_size}, LR: {learning_rate}, Dropout: {dropout}"
                )
                print(f"Файл: {filename}")
                print(f"Точность на тестовой выборке: {test_acc:.2f}%")
                print(f"{'=' * 70}\n")

                results.append(
                    {
                        "model": model_type,
                        "batch_size": batch_size,
                        "learning_rate": learning_rate,
                        "dropout": dropout,
                        "test_acc": test_acc,
                    }
                )
                continue

            try:
                test_acc = train_single_model(
                    model_type=model_type,
                    train_dir=train_dir,
                    test_dir=test_dir,
                    epochs=epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    dropout=dropout,
                    device=device,
                    save_dir=save_dir,
                )

                results.append(
                    {
                        "model": model_type,
                        "batch_size": batch_size,
                        "learning_rate": learning_rate,
                        "dropout": dropout,
                        "test_acc": test_acc,
                    }
                )

            except (OSError, RuntimeError, torch.cuda.OutOfMemoryError) as e:
                print(f"\nОШИБКА при обучении {model_type} с гиперпараметрами:")
                print(
                    f"  batch_size={batch_size}, lr={learning_rate}, dropout={dropout}"
                )
                print(f"  Ошибка: {e}\n")
                import traceback

                traceback.print_exc()

    # Вывод итоговых результатов
    print(f"\n{'=' * 70}")
    print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
    print(f"{'=' * 70}\n")

    # Сортируем по точности
    results_sorted = sorted(results, key=lambda x: x["test_acc"], reverse=True)

    print(f"{'Модель':<15} {'Батч':<6} {'LR':<8} {'Dropout':<8} {'Accuracy':<10}")
    print("-" * 70)
    for r in results_sorted:
        print(
            f"{r['model']:<15} {r['batch_size']:<6} {r['learning_rate']:<8} {r['dropout']:<8} {r['test_acc']:.2f}%"
        )

    print(f"\n{'=' * 70}")
    if results_sorted:
        print("Лучшая модель:")
        best = results_sorted[0]
        print(
            f"{best['model']} - batch_size={best['batch_size']}, lr={best['learning_rate']}, "
            f"dropout={best['dropout']}, accuracy={best['test_acc']:.2f}%"
        )
    else:
        print("Нет результатов для сравнения")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
