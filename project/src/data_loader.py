from pathlib import Path
from typing import ClassVar

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms


class FER2013Dataset(Dataset):
    """Датасет для распознавания эмоций FER2013."""

    EMOTIONS: ClassVar[dict[int, str]] = {
        0: "angry",
        1: "disgust",
        2: "fear",
        3: "happy",
        4: "sad",
        5: "surprise",
        6: "neutral",
    }

    def __init__(self, root_dir, split="train", transform=None):
        """
        Аргументы:
            root_dir: Путь к директории датасета
            split: 'train', 'test' или None (если root_dir уже содержит папки с эмоциями)
            transform: Необязательная трансформация для применения к изображениям
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform
        self.samples = []
        self.labels = []

        # Определяем директорию для загрузки
        if split is None:
            # Используем root_dir напрямую (уже содержит папки с эмоциями)
            data_dir = self.root_dir
            split_name = "custom"
        else:
            # Используем root_dir/split
            data_dir = self.root_dir / split
            split_name = split

        if not data_dir.exists():
            raise ValueError(f"Директория данных {data_dir} не существует")

        # Перебираем папки с эмоциями
        for emotion_idx, emotion_name in self.EMOTIONS.items():
            emotion_dir = data_dir / emotion_name
            if not emotion_dir.exists():
                print(f"Предупреждение: {emotion_dir} не существует, пропускаем")
                continue

            # Получаем все файлы изображений
            image_files = list(emotion_dir.glob("*.jpg")) + list(
                emotion_dir.glob("*.png")
            )

            for img_path in image_files:
                self.samples.append(str(img_path))
                self.labels.append(emotion_idx)

        print(f"Loaded {len(self.samples)} samples for {split_name} split")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path = self.samples[index]
        label = self.labels[index]

        # Загружаем изображение
        image = Image.open(img_path).convert("L")  # Конвертируем в оттенки серого

        if self.transform:
            image = self.transform(image)

        return image, label


def get_data_loaders(data_dir, batch_size=32, num_workers=4):
    """
    Создать загрузчики данных для обучения и тестирования.

    Аргументы:
        data_dir: Путь к директории датасета
        batch_size: Размер батча для обучения
        num_workers: Количество воркеров для загрузки данных

    Возвращает:
        train_loader, test_loader
    """
    # pin_memory только для CUDA
    pin_memory = torch.cuda.is_available()

    # Определяем трансформации
    train_transform = transforms.Compose(
        [
            transforms.Resize((48, 48)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    # Создаем датасеты
    train_dataset = FER2013Dataset(data_dir, split="train", transform=train_transform)
    test_dataset = FER2013Dataset(data_dir, split="test", transform=test_transform)

    # Создаем загрузчики данных
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, test_loader


def get_data_loaders_from_separate_dirs(
    train_dir, test_dir, batch_size=32, num_workers=4
):
    """
    Создать загрузчики данных из отдельных директорий для обучения и тестирования.

    Аргументы:
        train_dir: Путь к директории тренировочных данных (должна содержать папки с эмоциями)
        test_dir: Путь к директории тестовых данных (должна содержать папки с эмоциями)
        batch_size: Размер батча для обучения
        num_workers: Количество воркеров для загрузки данных

    Возвращает:
        train_loader, test_loader
    """
    # pin_memory только для CUDA
    pin_memory = torch.cuda.is_available()

    # Определяем трансформации
    train_transform = transforms.Compose(
        [
            transforms.Resize((48, 48)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    # Создаем датасеты (split=None, так как директории уже содержат папки с эмоциями)
    train_dataset = FER2013Dataset(train_dir, split=None, transform=train_transform)
    test_dataset = FER2013Dataset(test_dir, split=None, transform=test_transform)

    # Создаем загрузчики данных
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, test_loader


def get_data_loaders_single_dir_split(
    data_dir, test_split=0.2, batch_size=32, num_workers=4
):
    """
    Создать загрузчики данных из одной директории с процентным разделением.

    Аргументы:
        data_dir: Путь к директории датасета
        test_split: Процент данных для тестирования (от 0.0 до 1.0)
        batch_size: Размер батча для обучения
        num_workers: Количество воркеров для загрузки данных

    Возвращает:
        train_loader, test_loader
    """
    # pin_memory только для CUDA
    pin_memory = torch.cuda.is_available()

    # Определяем трансформации
    train_transform = transforms.Compose(
        [
            transforms.Resize((48, 48)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.Resize((48, 48)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    # Создаем полный датасет из train выборки
    full_dataset = FER2013Dataset(data_dir, split="train", transform=None)

    # Вычисляем размеры разделения
    total_size = len(full_dataset)
    test_size = int(total_size * test_split)
    train_size = total_size - test_size

    print(f"Всего примеров: {total_size}")
    print(f"Примеров для обучения: {train_size} ({100 * (1 - test_split):.1f}%)")
    print(f"Примеров для тестирования: {test_size} ({100 * test_split:.1f}%)")

    # Разделяем датасет
    train_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42),
    )

    # Применяем трансформации
    train_dataset.dataset.transform = train_transform
    test_dataset.dataset.transform = test_transform

    # Создаем загрузчики данных
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, test_loader
