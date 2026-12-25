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
├── app.py                 # Tkinter приложение
├── main.py                # Основной скрипт для обучения
├── requirements.txt       # Зависимости
└── README.md              # Документация
```

## Progress

### 1) Создание модели
- [x] Set up project structure
- [x] Загрузка датасета (data_loader.py)
- [x] Предобработка данных (preprocessing.py)
- [x] Создание модели (model.py)
- [x] Обучение модели (train.py)
- [x] Сохранение модели (utils.py)

### 2) Создание приложения на tkinter
- [x] Загрузка изображения (app.py)
- [x] Предобработка лица (inference.py)
- [x] Распознавание эмоции с помощью модели (inference.py)
- [x] Отображение результата и уверенности модели (app.py)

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

### Training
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
- `--model_type`: Model type 'standard' or 'lite' (default: 'standard')
- `--batch_size`: Batch size for training (default: 32)
- `--num_epochs`: Number of epochs to train (default: 50)
- `--learning_rate`: Learning rate (default: 0.001)
- `--num_workers`: Number of workers for data loading (default: 4)
- `--save_dir`: Directory to save models (default: 'models')
- `--device`: Device to train on (default: cuda if available, else cpu)
- `--no_tensorboard`: Disable TensorBoard logging

### Application
To run the GUI application:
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

The project includes two CNN models:

### Standard Model (EmotionCNN)
- 6 convolutional layers with batch normalization
- 3 max pooling layers
- 3 fully connected layers with dropout
- ~1.5M parameters

### Lite Model (EmotionCNNLite)
- 4 convolutional layers with batch normalization
- 2 max pooling layers
- 2 fully connected layers with dropout
- ~0.5M parameters

## Emotion Classes

The model recognizes 7 emotions:
1. Angry (Злость)
2. Disgust (Отвращение)
3. Fear (Страх)
4. Happy (Радость)
5. Sad (Грусть)
6. Surprise (Удивление)
7. Neutral (Спокойствие)
