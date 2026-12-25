import os
from pathlib import Path

import torch


def save_model(
    model,
    optimizer,
    epoch,
    val_acc,
    val_loss,
    save_path,
    history=None,
    model_type="standard",
):
    """
    Сохранить чекпоинт модели.

    Args:
        model: Модель для сохранения
        optimizer: Состояние оптимизатора
        epoch: Текущая эпоха
        val_acc: Точность на валидации
        val_loss: Потери на валидации
        save_path: Путь для сохранения модели
        history: Опциональная история обучения
        model_type: Тип модели (для последующей загрузки)
    """
    # Создать директорию, если она не существует
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_acc": val_acc,
        "val_loss": val_loss,
        "model_type": model_type,
    }

    if history is not None:
        checkpoint["history"] = history

    torch.save(checkpoint, save_path)
    print(f"Модель сохранена в {save_path}")


def load_model(model, checkpoint_path, optimizer=None, device="cpu"):
    """
    Загрузить модель из чекпоинта.

    Args:
        model: Модель для загрузки весов
        checkpoint_path: Путь к файлу чекпоинта
        optimizer: Опциональный оптимизатор для загрузки состояния
        device: Устройство для загрузки модели

    Returns:
        model, optimizer (если предоставлен) и информация о чекпоинте
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Чекпоинт не найден: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    print(f"Модель загружена из {checkpoint_path}")
    print(f"Эпоха: {checkpoint.get('epoch', 'N/A')}")
    print(f"Точность на валидации: {checkpoint.get('val_acc', 'N/A'):.2f}%")
    print(f"Тип модели: {checkpoint.get('model_type', 'unknown')}")

    info = {
        "epoch": checkpoint.get("epoch", 0),
        "val_acc": checkpoint.get("val_acc", 0),
        "val_loss": checkpoint.get("val_loss", 0),
        "history": checkpoint.get("history", None),
        "model_type": checkpoint.get("model_type", "standard"),
    }

    return model, optimizer, info


def load_model_for_inference(
    checkpoint_path, model_class, model_kwargs=None, device="cpu"
):
    """
    Загрузить модель для инференса.

    Args:
        checkpoint_path: Путь к файлу чекпоинта
        model_class: Класс модели для инстанцирования
        model_kwargs: Опциональные параметры для инициализации модели
        device: Устройство для загрузки модели

    Returns:
        Загруженная модель в режиме оценки
    """
    if model_kwargs is None:
        model_kwargs = {}

    # Создать экземпляр модели
    model = model_class(**model_kwargs)

    # Загрузить веса
    model, _, _ = load_model(model, checkpoint_path, device=device)

    # Установить режим оценки
    model.eval()

    return model


def get_latest_checkpoint(checkpoint_dir):
    """
    Получить путь к последнему чекпоинту в директории.

    Args:
        checkpoint_dir: Директория с чекпоинтами

    Returns:
        Путь к последнему чекпоинту или None, если чекпоинты не найдены
    """
    checkpoint_dir = Path(checkpoint_dir)

    if not checkpoint_dir.exists():
        return None

    # Получить все .pth файлы
    checkpoints = list(checkpoint_dir.glob("*.pth"))

    if not checkpoints:
        return None

    # Сортировать по времени изменения
    checkpoints.sort(key=lambda x: x.stat().st_mtime, reverse=True)

    return str(checkpoints[0])
