import os
from pathlib import Path

import torch


def save_model(model, optimizer, epoch, val_acc, val_loss, save_path, history=None, model_type='standard'):
    """
    Save model checkpoint.
    
    Args:
        model: The model to save
        optimizer: The optimizer state
        epoch: Current epoch
        val_acc: Validation accuracy
        val_loss: Validation loss
        save_path: Path to save the model
        history: Optional training history
        model_type: Type of model (for loading later)
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc,
        'val_loss': val_loss,
        'model_type': model_type
    }
    
    if history is not None:
        checkpoint['history'] = history
    
    torch.save(checkpoint, save_path)
    print(f"Model saved to {save_path}")


def load_model(model, checkpoint_path, optimizer=None, device='cpu'):
    """
    Load model from checkpoint.
    
    Args:
        model: The model to load weights into
        checkpoint_path: Path to the checkpoint file
        optimizer: Optional optimizer to load state into
        device: Device to load the model on
    
    Returns:
        model, optimizer (if provided), and checkpoint info
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Model loaded from {checkpoint_path}")
    print(f"Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"Validation accuracy: {checkpoint.get('val_acc', 'N/A'):.2f}%")
    print(f"Model type: {checkpoint.get('model_type', 'unknown')}")
    
    info = {
        'epoch': checkpoint.get('epoch', 0),
        'val_acc': checkpoint.get('val_acc', 0),
        'val_loss': checkpoint.get('val_loss', 0),
        'history': checkpoint.get('history', None),
        'model_type': checkpoint.get('model_type', 'standard')
    }
    
    return model, optimizer, info


def load_model_for_inference(checkpoint_path, model_class, model_kwargs=None, device='cpu'):
    """
    Load model for inference only.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        model_class: The model class to instantiate
        model_kwargs: Optional kwargs for model initialization
        device: Device to load the model on
    
    Returns:
        Loaded model in evaluation mode
    """
    if model_kwargs is None:
        model_kwargs = {}
    
    # Create model instance
    model = model_class(**model_kwargs)
    
    # Load weights
    model, _, _ = load_model(model, checkpoint_path, device=device)
    
    # Set to evaluation mode
    model.eval()
    
    return model


def get_latest_checkpoint(checkpoint_dir):
    """
    Get the path to the latest checkpoint in a directory.
    
    Args:
        checkpoint_dir: Directory containing checkpoints
    
    Returns:
        Path to the latest checkpoint or None if no checkpoints found
    """
    checkpoint_dir = Path(checkpoint_dir)
    
    if not checkpoint_dir.exists():
        return None
    
    # Get all .pth files
    checkpoints = list(checkpoint_dir.glob('*.pth'))
    
    if not checkpoints:
        return None
    
    # Sort by modification time
    checkpoints.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    
    return str(checkpoints[0])
