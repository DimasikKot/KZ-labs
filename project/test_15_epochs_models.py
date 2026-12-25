"""
Скрипт для тестирования моделей с 15 эпохами из папки compare и генерации markdown таблицы.
"""

import os
import re

import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from src.data_loader import get_data_loaders_from_separate_dirs
from src.model import get_model
from tqdm import tqdm


def parse_model_filename(filename):
    """
    Extract parameters from model filename.

    Format: FER2013_{model}_epochs{E}_batch{B}_lr{LR}_dropout{D}_acc{A}.pth
    """
    pattern = r"FER2013_(.+?)_epochs(\d+)_batch(\d+)_lr([\d.]+)_dropout([\d.]+)_acc([\d.]+)\.pth"
    match = re.match(pattern, filename)

    if match:
        return {
            "model_type": match.group(1),
            "epochs": int(match.group(2)),
            "batch_size": int(match.group(3)),
            "learning_rate": float(match.group(4)),
            "dropout": float(match.group(5)),
            "accuracy": float(match.group(6)),
            "filename": filename,
        }
    return None


def load_model_from_checkpoint(checkpoint_path, device):
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    model_type = checkpoint.get("model_type", "standard")
    dropout = checkpoint.get("dropout", 0.5)

    model = get_model(model_type=model_type, num_classes=7, dropout=dropout)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, model_type


def evaluate_model(model, test_loader, device):
    """
    Evaluate model on test dataset.

    Returns:
        dict: Model metrics
    """
    model.eval()
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing", leave=False):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    # Вычисляем метрики
    accuracy = (sum([1 for a, b in zip(all_labels, all_predictions) if a == b]) / len(all_labels)) * 100

    precision_per_class = precision_score(
        all_labels, all_predictions, average=None, zero_division=0
    )
    recall_per_class = recall_score(all_labels, all_predictions, average=None, zero_division=0)
    f1_per_class = f1_score(all_labels, all_predictions, average=None, zero_division=0)

    macro_precision = precision_score(all_labels, all_predictions, average="macro", zero_division=0)
    macro_recall = recall_score(all_labels, all_predictions, average="macro", zero_division=0)
    macro_f1 = f1_score(all_labels, all_predictions, average="macro", zero_division=0)

    balanced_acc = balanced_accuracy_score(all_labels, all_predictions)

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "precision_per_class": precision_per_class,
        "recall_per_class": recall_per_class,
        "f1_per_class": f1_per_class,
    }


def generate_markdown_table(results):
    """Generate markdown table with results."""
    # Sort by accuracy
    results_sorted = sorted(results, key=lambda x: x["test_accuracy"], reverse=True)

    md = "# FER2013 Model Comparison (15 Epochs Only)\n\n"
    md += "| Model | Epochs | Batch | LR | Dropout | Accuracy (file) | Accuracy (test) | Macro F1 | Macro Precision | Macro Recall | Balanced Acc |\n"
    md += "|-------|--------|-------|----|---------|-----------------|-----------------|----------|------------------|---------------|-------------|\n"

    for r in results_sorted:
        md += f"| {r['model_type']} | {r['epochs']} | {r['batch_size']} | {r['learning_rate']} | {r['dropout']} | {r['file_accuracy']:.2f}% | {r['test_accuracy']:.2f}% | {r['macro_f1']:.4f} | {r['macro_precision']:.4f} | {r['macro_recall']:.4f} | {r['balanced_accuracy']:.4f} |\n"

    # Add detailed table with per-class metrics
    md += "\n## Per-class Metrics\n\n"
    md += "| Model | Accuracy | Angry (P/R/F1) | Disgust (P/R/F1) | Fear (P/R/F1) | Happy (P/R/F1) | Sad (P/R/F1) | Surprise (P/R/F1) | Neutral (P/R/F1) |\n"
    md += "|-------|----------|---------------|------------------|---------------|---------------|-------------|------------------|----------------|\n"

    emotion_names = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

    for r in results_sorted:
        class_metrics = []
        for i in range(7):
            p = r["precision_per_class"][i]
            rec = r["recall_per_class"][i]
            f1 = r["f1_per_class"][i]
            class_metrics.append(f"{p:.3f}/{rec:.3f}/{f1:.3f}")

        md += f"| {r['model_type']} | {r['test_accuracy']:.2f}% | {' | '.join(class_metrics)} |\n"

    return md


def main():
    """Главная функция."""
    # Параметры
    models_dir = r"C:\Syncthink\WORK\KZ labs\models\compare"
    train_dir = r"C:\Syncthink\WORK\KZ labs\project\data\train"
    test_dir = r"C:\Syncthink\WORK\KZ labs\project\data\test"
    output_file = r"C:\Syncthink\WORK\KZ labs\models\compare\results_15_epochs.md"

    # Устройство
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}\n")

    # Получаем список файлов моделей
    model_files = [f for f in os.listdir(models_dir) if f.endswith(".pth")]
    print(f"Found models: {len(model_files)}\n")

    # Фильтруем только модели с 15 эпохами
    model_files_15_epochs = []
    for model_file in model_files:
        params = parse_model_filename(model_file)
        if params and params["epochs"] == 15:
            model_files_15_epochs.append(model_file)

    print(f"Found models with 15 epochs: {len(model_files_15_epochs)}\n")

    if not model_files_15_epochs:
        print("No models with 15 epochs found!")
        return

    # Загружаем тестовый датасет
    print("Loading test dataset...")
    _, test_loader = get_data_loaders_from_separate_dirs(
        train_dir=train_dir,
        test_dir=test_dir,
        batch_size=32,
        num_workers=2,
    )
    print("Test dataset loaded\n")

    # Результаты
    results = []

    # Тестируем каждую модель
    for model_file in model_files_15_epochs:
        print(f"\n{'=' * 70}")
        print(f"Testing: {model_file}")
        print(f"{'=' * 70}")

        # Парсим параметры из имени файла
        params = parse_model_filename(model_file)
        if not params:
            print(f"Failed to parse filename: {model_file}")
            continue

        print(f"Model: {params['model_type']}")
        print(f"Epochs: {params['epochs']}, Batch: {params['batch_size']}, LR: {params['learning_rate']}, Dropout: {params['dropout']}")
        print(f"Accuracy from file: {params['accuracy']:.2f}%")

        # Загружаем модель
        checkpoint_path = os.path.join(models_dir, model_file)
        try:
            model, model_type = load_model_from_checkpoint(checkpoint_path, device)
            print("Model loaded")
        except Exception as e:
            print(f"Error loading model: {e}")
            continue

        # Тестируем модель
        try:
            metrics = evaluate_model(model, test_loader, device)
            print(f"Test Accuracy: {metrics['accuracy']:.2f}%")
            print(f"Macro F1: {metrics['macro_f1']:.4f}")
            print(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
        except Exception as e:
            print(f"Error during testing: {e}")
            import traceback
            traceback.print_exc()
            continue

        # Сохраняем результаты
        results.append({
            "model_type": params["model_type"],
            "epochs": params["epochs"],
            "batch_size": params["batch_size"],
            "learning_rate": params["learning_rate"],
            "dropout": params["dropout"],
            "file_accuracy": params["accuracy"],
            "test_accuracy": metrics["accuracy"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "macro_f1": metrics["macro_f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "precision_per_class": metrics["precision_per_class"],
            "recall_per_class": metrics["recall_per_class"],
            "f1_per_class": metrics["f1_per_class"],
        })

    # Генерируем markdown таблицу
    print(f"\n{'=' * 70}")
    print("Generating markdown table...")
    print(f"{'=' * 70}")

    md_content = generate_markdown_table(results)

    # Сохраняем в файл
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"Table saved: {output_file}")

    # Выводим сводку
    print(f"\n{'=' * 70}")
    print("RESULTS SUMMARY (15 Epochs Only)")
    print(f"{'=' * 70}\n")

    if results:
        results_sorted = sorted(results, key=lambda x: x["test_accuracy"], reverse=True)
        print(f"{'Model':<15} {'Accuracy':<10} {'Macro F1':<10} {'Balanced Acc':<12}")
        print("-" * 70)
        for r in results_sorted:
            print(f"{r['model_type']:<15} {r['test_accuracy']:<10.2f}% {r['macro_f1']:<10.4f} {r['balanced_accuracy']:<12.4f}")

        print(f"\nBest model: {results_sorted[0]['model_type']} with accuracy {results_sorted[0]['test_accuracy']:.2f}%")
    else:
        print("No results")


if __name__ == "__main__":
    main()
