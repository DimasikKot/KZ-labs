import os
import time

import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


def train_epoch(model, train_loader, criterion, optimizer, device, log_callback=None):
    """
    Обучение в течение одной эпохи.

    Аргументы:
        model: Модель для обучения
        train_loader: Загрузчик тренировочных данных
        criterion: Функция потерь
        optimizer: Оптимизатор
        device: Устройство для обучения
        log_callback: Необязательная функция обратного вызова для логирования

    Возвращает:
        Средняя потеря и точность за эпоху
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc="Обучение")
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        # Обнуляем градиенты
        optimizer.zero_grad()

        # Прямой проход
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Обратный проход
        loss.backward()
        optimizer.step()

        # Статистика
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # Update progress bar
        pbar.set_postfix(
            {"loss": f"{loss.item():.4f}", "acc": f"{100 * correct / total:.2f}%"}
        )

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total

    if log_callback:
        log_callback(f"Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%")

    return epoch_loss, epoch_acc


def validate(
    model, val_loader, criterion, device, log_callback=None, compute_metrics=False
):
    """
    Валидация модели.

    Аргументы:
        model: Модель для валидации
        val_loader: Загрузчик валидационных данных
        criterion: Функция потерь
        device: Устройство для валидации
        log_callback: Необязательная функция обратного вызова для логирования
        compute_metrics: Вычислять ли дополнительные метрики (precision, recall, F1)

    Возвращает:
        Средняя потеря и точность (и словарь метрик, если compute_metrics=True)
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Валидация")
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            # Прямой проход
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Статистика
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            if compute_metrics:
                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())

            # Update progress bar
            pbar.set_postfix(
                {"loss": f"{loss.item():.4f}", "acc": f"{100 * correct / total:.2f}%"}
            )

    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100 * correct / total

    if log_callback:
        log_callback(f"Val Loss: {epoch_loss:.4f}, Val Acc: {epoch_acc:.2f}%")

    if compute_metrics:
        metrics = compute_metrics(all_labels, all_predictions, log_callback)
        return epoch_loss, epoch_acc, metrics

    return epoch_loss, epoch_acc


def compute_metrics(labels, predictions, log_callback=None):
    """
    Вычислить метрики для каждого класса.

    Аргументы:
        labels: Истинные метки
        predictions: Предсказанные метки
        log_callback: Необязательная функция обратного вызова для логирования

    Возвращает:
        Словарь с метриками
    """
    if log_callback:
        log_callback("\n" + "=" * 60)
        log_callback("Метрики для каждого класса:")
        log_callback("=" * 60)

    # Названия классов эмоций (стандартные для FER2013)
    emotion_names = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

    # Вычисляем метрики для каждого класса
    precision_per_class = precision_score(
        labels, predictions, average=None, zero_division=0
    )
    recall_per_class = recall_score(labels, predictions, average=None, zero_division=0)
    f1_per_class = f1_score(labels, predictions, average=None, zero_division=0)

    # Macro метрики
    macro_precision = precision_score(
        labels, predictions, average="macro", zero_division=0
    )
    macro_recall = recall_score(labels, predictions, average="macro", zero_division=0)
    macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)

    # Сбалансированная точность
    balanced_acc = balanced_accuracy_score(labels, predictions)

    if log_callback:
        for i, emotion in enumerate(emotion_names):
            log_callback(
                f"{emotion:10s} | Precision: {precision_per_class[i]:.4f} | Recall: {recall_per_class[i]:.4f} | F1: {f1_per_class[i]:.4f}"
            )

        log_callback("-" * 60)
        log_callback(
            f"Macro Precision: {macro_precision:.4f} (средняя точность по всем классам)"
        )
        log_callback(
            f"Macro Recall: {macro_recall:.4f} (средняя полнота по всем классам)"
        )
        log_callback(
            f"Macro F1: {macro_f1:.4f} (среднее гармоническое precision и recall)"
        )
        log_callback(
            f"Сбалансированная точность: {balanced_acc:.4f} (учитывает дисбаланс классов)"
        )
        log_callback("=" * 60)

    return {
        "precision_per_class": precision_per_class,
        "recall_per_class": recall_per_class,
        "f1_per_class": f1_per_class,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
    }


def train_model(
    model,
    train_loader,
    val_loader,
    num_epochs=50,
    learning_rate=0.001,
    device="cuda",
    save_dir="models",
    use_tensorboard=True,
    log_callback=None,
    model_type="standard",
):
    """
    Обучение модели.

    Аргументы:
        model: Модель для обучения
        train_loader: Загрузчик тренировочных данных
        val_loader: Загрузчик валидационных данных
        num_epochs: Количество эпох для обучения
        learning_rate: Скорость обучения
        device: Устройство для обучения
        save_dir: Директория для сохранения чекпоинтов
        use_tensorboard: Использовать ли TensorBoard для логирования
        log_callback: Необязательная функция обратного вызова для логирования
        model_type: Тип модели (для сохранения в чекпоинте)

    Возвращает:
        История обучения
    """
    # Создаем директорию для сохранения
    os.makedirs(save_dir, exist_ok=True)

    # Переносим модель на устройство
    model = model.to(device)

    # Функция потерь и оптимизатор
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    # Писатель TensorBoard
    writer = None
    if use_tensorboard:
        log_dir = os.path.join(save_dir, "logs", f"run_{int(time.time())}")
        writer = SummaryWriter(log_dir)

    # История обучения
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    best_val_acc = 0.0

    if log_callback:
        log_callback(f"Обучение на {device}")
        log_callback(f"Количество эпох: {num_epochs}")
        log_callback(f"Скорость обучения: {learning_rate}")
        log_callback("-" * 50)
    else:
        print(f"Обучение на {device}")
        print(f"Количество эпох: {num_epochs}")
        print(f"Скорость обучения: {learning_rate}")
        print("-" * 50)

    for epoch in range(num_epochs):
        if log_callback:
            log_callback(f"\nЭпоха {epoch + 1}/{num_epochs}")
        else:
            print(f"\nЭпоха {epoch + 1}/{num_epochs}")

        # Обучаем
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, log_callback
        )

        # Валидируем
        val_loss, val_acc = validate(model, val_loader, criterion, device, log_callback)

        # Обновляем скорость обучения
        scheduler.step(val_loss)

        # Сохраняем историю
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Логируем в TensorBoard
        if writer:
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("Accuracy/val", val_acc, epoch)
            writer.add_scalar("Learning_rate", optimizer.param_groups[0]["lr"], epoch)

        # Сохраняем лучшую модель
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = os.path.join(save_dir, "best_model.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "model_type": model_type,
                    "model_class": model.__class__.__name__,
                },
                best_model_path,
            )
            if log_callback:
                log_callback(
                    f"Сохранена лучшая модели с точностью валидации: {val_acc:.2f}%"
                )
            else:
                print(f"Сохранена лучшая модель с точностью валидации: {val_acc:.2f}%")

        # Сохраняем чекпоинт каждые 10 эпох
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(
                save_dir, f"checkpoint_epoch_{epoch + 1}.pth"
            )
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_acc": val_acc,
                    "val_loss": val_loss,
                    "history": history,
                    "model_type": model_type,
                    "model_class": model.__class__.__name__,
                },
                checkpoint_path,
            )

    if writer:
        writer.close()

    if log_callback:
        log_callback("\nОбучение завершено!")
        log_callback(f"Лучшая точность валидации: {best_val_acc:.2f}%")
    else:
        print("\nОбучение завершено!")
        print(f"Лучшая точность валидации: {best_val_acc:.2f}%")

    # Вычисляем метрики на лучшей модели
    if log_callback:
        log_callback("\nВычисляем метрики на лучшей модели...")
    else:
        print("\nВычисляем метрики на лучшей модели...")

    # Загружаем лучшую модель
    best_model_path = os.path.join(save_dir, "best_model.pth")
    if os.path.exists(best_model_path):
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

        # Валидируем с вычислением метрик
        _, _, _ = validate(
            model, val_loader, criterion, device, log_callback, compute_metrics=True
        )

        if log_callback:
            log_callback("\n" + "=" * 60)
            log_callback("Важно: одной общей accuracy недостаточно:")
            log_callback("при тестировании следует дополнительно анализировать")
            log_callback("precision, recall и F1-score отдельно для каждого класса,")
            log_callback("а также macro-F1 и сбалансированную точность.")
            log_callback("=" * 60)

    return history
