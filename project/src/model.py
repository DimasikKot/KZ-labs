import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class EmotionCNN(nn.Module):
    """CNN модель для распознавания эмоций по мимике лица."""
    
    def __init__(self, num_classes=7, dropout=0.5):
        """
        Аргументы:
            num_classes: Количество классов эмоций (7 для FER2013)
            dropout: Коэффициент dropout
        """
        super(EmotionCNN, self).__init__()
        
        # Сверточные слои
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        self.conv6 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.bn6 = nn.BatchNorm2d(256)
        
        # Пулинг
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Полносвязные слои
        self.fc1 = nn.Linear(256 * 6 * 6, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # Блок 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        
        # Блок 2
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)
        
        # Блок 3
        x = F.relu(self.bn5(self.conv5(x)))
        x = F.relu(self.bn6(self.conv6(x)))
        x = self.pool(x)
        
        # Разворачиваем
        x = x.view(x.size(0), -1)
        
        # Полносвязные слои
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        
        return x


class EmotionCNNLite(nn.Module):
    """Облегченная CNN модель для распознавания эмоций."""
    
    def __init__(self, num_classes=7, dropout=0.5):
        """
        Аргументы:
            num_classes: Количество классов эмоций (7 для FER2013)
            dropout: Коэффициент dropout
        """
        super(EmotionCNNLite, self).__init__()
        
        # Сверточные слои
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(128)
        
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn5 = nn.BatchNorm2d(256)
        
        # Пулинг
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Полносвязные слои
        # После 3 пулингов: 48 -> 24 -> 12 -> 6
        # Размер: 256 * 6 * 6 = 9216
        self.fc1 = nn.Linear(256 * 6 * 6, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        # Блок 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)  # 48 -> 24
        
        # Блок 2
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)  # 24 -> 12
        
        # Блок 3
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.pool(x)  # 12 -> 6
        
        # Разворачиваем
        x = x.view(x.size(0), -1)
        
        # Полносвязные слои
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        
        return x


class ResNetEmotion(nn.Module):
    """Модель на основе ResNet для распознавания эмоций."""
    
    def __init__(self, num_classes=7, resnet_type='resnet18', dropout=0.5):
        """
        Аргументы:
            num_classes: Количество классов эмоций (7 для FER2013)
            resnet_type: Тип ResNet ('resnet18', 'resnet34', 'resnet50')
            dropout: Коэффициент dropout
        """
        super(ResNetEmotion, self).__init__()
        
        # Загружаем предобученный ResNet
        if resnet_type == 'resnet18':
            self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        elif resnet_type == 'resnet34':
            self.backbone = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        elif resnet_type == 'resnet50':
            self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        else:
            raise ValueError(f"Неизвестный тип ResNet: {resnet_type}")
        
        # Изменяем первый сверточный слой для приема grayscale изображения
        original_conv = self.backbone.conv1
        self.backbone.conv1 = nn.Conv2d(
            1, 64,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False
        )
        
        # Инициализируем новый сверточный слой усредненными весами из RGB
        with torch.no_grad():
            self.backbone.conv1.weight[:] = original_conv.weight.mean(dim=1, keepdim=True)
        
        # Изменяем финальный полносвязный слой
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)


class EfficientNetEmotion(nn.Module):
    """Модель на основе EfficientNet для распознавания эмоций."""
    
    def __init__(self, num_classes=7, efficientnet_type='efficientnet_b0', dropout=0.5):
        """
        Аргументы:
            num_classes: Количество классов эмоций (7 для FER2013)
            efficientnet_type: Тип EfficientNet ('efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2')
            dropout: Коэффициент dropout
        """
        super(EfficientNetEmotion, self).__init__()
        
        # Загружаем предобученный EfficientNet
        if efficientnet_type == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        elif efficientnet_type == 'efficientnet_b1':
            self.backbone = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT)
        elif efficientnet_type == 'efficientnet_b2':
            self.backbone = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT)
        else:
            raise ValueError(f"Неизвестный тип EfficientNet: {efficientnet_type}")
        
        # Изменяем первый сверточный слой для приема grayscale изображения
        original_conv = self.backbone.features[0][0]
        self.backbone.features[0][0] = nn.Conv2d(
            1, 32,
            kernel_size=original_conv.kernel_size,
            stride=original_conv.stride,
            padding=original_conv.padding,
            bias=False
        )
        
        # Инициализируем новый сверточный слой усредненными весами из RGB
        with torch.no_grad():
            self.backbone.features[0][0].weight[:] = original_conv.weight.mean(dim=1, keepdim=True)
        
        # Изменяем классификатор
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout, inplace=True),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)


def get_model(model_type='standard', num_classes=7, dropout=0.5, **kwargs):
    """
    Получить модель по типу.
    
    Аргументы:
        model_type: 'standard', 'lite', 'resnet18', 'resnet34', 'resnet50', 
                   'efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2'
        num_classes: Количество классов эмоций
        dropout: Коэффициент dropout
        **kwargs: Дополнительные параметры, специфичные для модели
    
    Возвращает:
        Экземпляр модели
    """
    if model_type == 'standard':
        return EmotionCNN(num_classes=num_classes, dropout=dropout)
    elif model_type == 'lite':
        return EmotionCNNLite(num_classes=num_classes, dropout=dropout)
    elif model_type in ['resnet18', 'resnet34', 'resnet50']:
        return ResNetEmotion(num_classes=num_classes, resnet_type=model_type, dropout=dropout)
    elif model_type in ['efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2']:
        return EfficientNetEmotion(num_classes=num_classes, efficientnet_type=model_type, dropout=dropout)
    else:
        raise ValueError(f"Unknown model type: {model_type}")
