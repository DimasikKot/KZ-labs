import argparse
from pathlib import Path

import torch
from src.data_loader import get_data_loaders
from src.model import get_model
from src.train import train_model


def main():
    parser = argparse.ArgumentParser(description='Обучение модели распознавания эмоций')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Путь к директории с датасетом')
    parser.add_argument('--model_type', type=str, default='standard',
                        choices=['standard', 'lite'],
                        help='Тип модели для использования')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Размер батча для обучения')
    parser.add_argument('--num_epochs', type=int, default=50,
                        help='Количество эпох для обучения')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Скорость обучения')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Количество воркеров для загрузки данных')
    parser.add_argument('--save_dir', type=str, default='models',
                        help='Директория для сохранения моделей')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Устройство для обучения')
    parser.add_argument('--no_tensorboard', action='store_true',
                        help='Отключить логирование TensorBoard')
    
    args = parser.parse_args()

    # Проверить существование директории с данными
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Ошибка: Директория с данными {data_dir} не существует")
        print("Пожалуйста, скачайте датасет FER2013 с:")
        print("https://www.kaggle.com/datasets/msambare/fer2013")
        print("И распакуйте его в директорию data")
        return
    
    print(f"Используемое устройство: {args.device}")
    print(f"Директория с данными: {args.data_dir}")
    print(f"Тип модели: {args.model_type}")
    print(f"Размер батча: {args.batch_size}")
    print(f"Количество эпох: {args.num_epochs}")
    print("-" * 50)

    # Получить загрузчики данных
    print("Загрузка данных...")
    train_loader, test_loader = get_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # Создать модель
    print("Создание модели...")
    model = get_model(model_type=args.model_type, num_classes=7)

    # Обучить модель
    print("Начало обучения...")
    train_model(
        model=model,
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        device=args.device,
        save_dir=args.save_dir,
        use_tensorboard=not args.no_tensorboard
    )

    print("Обучение завершено!")
    print(f"Модели сохранены в: {args.save_dir}")


if __name__ == '__main__':
    main()
