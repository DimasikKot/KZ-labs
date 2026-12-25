# Emotion Recognition Project

Учебный проект по распознаванию эмоций на изображениях с помощью нейронных сетей.

## Dataset

- [FER2013](https://www.kaggle.com/datasets/msambare/fer2013) - Facial Expression Recognition 2013

## Project Structure

```
project/
├── data/                  # Датасет
├── models/                # Сохраненные модели
├── src/
│   ├── data_loader.py     # Загрузка датасета
│   ├── preprocessing.py   # Предобработка данных
│   ├── model.py           # Архитектура модели
│   ├── train.py           # Обучение модели
│   ├── utils.py           # Утилиты для сохранения/загрузки
│   └── inference.py       # Инференс и обработка лиц
├── app.py                 # Tkinter приложение для инференса
├── train_app.py           # Tkinter приложение для обучения
├── main.py                # Основной скрипт для обучения (CLI)
├── requirements.txt       # Зависимости
└── README.md              # Документация
```

## Progress

### 1) Создание модели

- [x] Set up project structure
- [x] Загрузка датасета (data_loader.py)
- [x] Предобработка данных (preprocessing.py)
- [x] Создание модели (model.py) - CNN, ResNet, EfficientNet
- [x] Обучение модели (train.py)
- [x] Сохранение модели (utils.py)

### 2) Создание приложения на tkinter для инференса

- [x] Загрузка изображения (app.py)
- [x] Предобработка лица (inference.py)
- [x] Распознавание эмоции с помощью модели (inference.py)
- [x] Отображение результата и уверенности модели (app.py)

### 3) Создание приложения на tkinter для обучения

- [x] Указание папки с изображениями (train_app.py)
- [x] Указание размеров тестовой выборки (train_app.py)
- [x] Выбор гиперпараметров (train_app.py)
- [x] Выбор модели (train_app.py)
- [x] Запуск обучения (train_app.py)

## Installation

```bash
pip install -r requirements.txt
```

## Dataset Setup

1. Download the FER2013 dataset from [Kaggle](https://www.kaggle.com/datasets/msambare/fer2013)
2. Extract the dataset to the `data/` directory
3. The directory structure should look like:

```
data/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── sad/
│   ├── surprise/
│   └── neutral/
└── test/
    ├── angry/
    ├── disgust/
    ├── fear/
    ├── happy/
    ├── sad/
    ├── surprise/
    └── neutral/
```

## Usage

### Training (CLI)

To train the model with default settings:

```bash
python main.py
```

With custom parameters:

```bash
python main.py --data_dir data --batch_size 64 --num_epochs 100 --learning_rate 0.0001
```

Available arguments:

- `--data_dir`: Path to the dataset directory (default: 'data')
- `--model_type`: Model type 'standard', 'lite', 'resnet18', 'resnet34', 'resnet50', 'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2' (default: 'standard')
- `--batch_size`: Batch size for training (default: 32)
- `--num_epochs`: Number of epochs to train (default: 50)
- `--learning_rate`: Learning rate (default: 0.001)
- `--num_workers`: Number of workers for data loading (default: 4)
- `--save_dir`: Directory to save models (default: 'models')
- `--device`: Device to train on (default: cuda if available, else cpu)
- `--no_tensorboard`: Disable TensorBoard logging

### Training (GUI)

To run the GUI training application:

```bash
python train_app.py
```

The training application allows you to:

1. **Указание папки с изображениями**: Выберите папку с датасетом FER2013
2. **Указание размеров тестовой выборки**: Установите процент тестовой выборки
3. **Выбор гиперпараметров**:
   - Количество эпох
   - Размер батча
   - Learning rate
   - Количество workers
   - Dropout
4. **Выбор модели**:
   - CNN (standard, lite)
   - ResNet (resnet18, resnet34, resnet50)
   - EfficientNet (efficientnet_b0, efficientnet_b1, efficientnet_b2)
5. **Запуск обучения**: Нажмите "Начать обучение" для запуска
6. **Мониторинг**: Просмотр логов обучения в реальном времени
7. **Остановка**: Возможность остановить обучение в любой момент

### Inference Application

To run the GUI application for emotion recognition:

```bash
python app.py
```

The application will:

1. Automatically try to load the best model from `models/best_model.pth`
2. Allow you to load images via the "Загрузить изображение" button
3. Detect faces and recognize emotions using the "Распознать эмоцию" button
4. Display the predicted emotion, confidence, and all probability scores
5. Draw face detection boxes on the image

## Model Architecture

The project includes multiple model architectures:

### Custom CNN Models

#### Standard Model (EmotionCNN)

- 6 convolutional layers with batch normalization
- 3 max pooling layers
- 3 fully connected layers with dropout
- ~1.5M parameters

#### Lite Model (EmotionCNNLite)

- 5 convolutional layers with batch normalization
- 3 max pooling layers
- 3 fully connected layers with dropout
- ~1M parameters

### Pretrained Models

#### ResNet Models

- **ResNet18**: ~11M parameters, pretrained on ImageNet
- **ResNet34**: ~21M parameters, pretrained on ImageNet
- **ResNet50**: ~25M parameters, pretrained on ImageNet
- Modified first convolutional layer to accept grayscale input
- Custom classifier head for 7 emotion classes

#### EfficientNet Models

- **EfficientNet-B0**: ~5M parameters, pretrained on ImageNet
- **EfficientNet-B1**: ~8M parameters, pretrained on ImageNet
- **EfficientNet-B2**: ~11M parameters, pretrained on ImageNet
- Modified first convolutional layer to accept grayscale input
- Custom classifier head for 7 emotion classes

## Emotion Classes

The model recognizes 7 emotions:

1. Angry (Злость)
2. Disgust (Отвращение)
3. Fear (Страх)
4. Happy (Радость)
5. Sad (Грусть)
6. Surprise (Удивление)
7. Neutral (Спокойствие)

## Evaluation Metrics

При тестировании моделей выводятся comprehensive метрики для каждого класса:

- **Precision**: Точность предсказаний для каждого класса
- **Recall**: Полнота для каждого класса
- **F1-score**: Гармоническое среднее precision и recall для каждого класса
- **Macro Precision**: Среднее precision по всем классам
- **Macro Recall**: Среднее recall по всем классам
- **Macro F1**: Среднее F1-score по всем классам
- **Сбалансированная точность**: Средняя recall по классам с учетом дисбаланса

**Важно**: одной общей accuracy недостаточно. При тестировании следует дополнительно анализировать precision, recall и F1-score отдельно для каждого класса, а также macro-F1 и сбалансированную точность.

Метрики автоматически вычисляются на лучшей модели после завершения обучения и выводятся в лог.
