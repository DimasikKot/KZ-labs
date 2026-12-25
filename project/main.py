import argparse
from pathlib import Path

import torch
from src.data_loader import get_data_loaders
from src.model import get_model
from src.train import train_model


def main():
    parser = argparse.ArgumentParser(description='Train emotion recognition model')
    parser.add_argument('--data_dir', type=str, default='data',
                        help='Path to the dataset directory')
    parser.add_argument('--model_type', type=str, default='standard',
                        choices=['standard', 'lite'],
                        help='Type of model to use')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=50,
                        help='Number of epochs to train')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of workers for data loading')
    parser.add_argument('--save_dir', type=str, default='models',
                        help='Directory to save models')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='Device to train on')
    parser.add_argument('--no_tensorboard', action='store_true',
                        help='Disable TensorBoard logging')
    
    args = parser.parse_args()
    
    # Check if data directory exists
    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory {data_dir} does not exist")
        print("Please download the FER2013 dataset from:")
        print("https://www.kaggle.com/datasets/msambare/fer2013")
        print("And extract it to the data directory")
        return
    
    print(f"Using device: {args.device}")
    print(f"Data directory: {args.data_dir}")
    print(f"Model type: {args.model_type}")
    print(f"Batch size: {args.batch_size}")
    print(f"Number of epochs: {args.num_epochs}")
    print("-" * 50)
    
    # Get data loaders
    print("Loading data...")
    train_loader, test_loader = get_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Create model
    print("Creating model...")
    model = get_model(model_type=args.model_type, num_classes=7)
    
    # Train model
    print("Starting training...")
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=test_loader,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        device=args.device,
        save_dir=args.save_dir,
        use_tensorboard=not args.no_tensorboard
    )
    
    print("Training completed!")
    print(f"Models saved to: {args.save_dir}")


if __name__ == '__main__':
    main()
