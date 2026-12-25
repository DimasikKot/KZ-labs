import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


def train_epoch(model, train_loader, criterion, optimizer, device, log_callback=None):
    """
    Train for one epoch.
    
    Args:
        model: The model to train
        train_loader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        log_callback: Optional callback function for logging
    
    Returns:
        Average loss and accuracy for the epoch
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100 * correct / total:.2f}%'
        })
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    if log_callback:
        log_callback(f"Train Loss: {epoch_loss:.4f}, Train Acc: {epoch_acc:.2f}%")
    
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device, log_callback=None):
    """
    Validate the model.
    
    Args:
        model: The model to validate
        val_loader: Validation data loader
        criterion: Loss function
        device: Device to validate on
        log_callback: Optional callback function for logging
    
    Returns:
        Average loss and accuracy
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation')
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100 * correct / total
    
    if log_callback:
        log_callback(f"Val Loss: {epoch_loss:.4f}, Val Acc: {epoch_acc:.2f}%")
    
    return epoch_loss, epoch_acc


def train_model(model, train_loader, val_loader, num_epochs=50, learning_rate=0.001, 
                device='cuda', save_dir='models', use_tensorboard=True, log_callback=None, model_type='standard'):
    """
    Train the model.
    
    Args:
        model: The model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of epochs to train
        learning_rate: Learning rate
        device: Device to train on
        save_dir: Directory to save checkpoints
        use_tensorboard: Whether to use TensorBoard logging
        log_callback: Optional callback function for logging
        model_type: Type of model (for saving in checkpoint)
    
    Returns:
        Training history
    """
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Move model to device
    model = model.to(device)
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )
    
    # TensorBoard writer
    writer = None
    if use_tensorboard:
        log_dir = os.path.join(save_dir, 'logs', f'run_{int(time.time())}')
        writer = SummaryWriter(log_dir)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    
    if log_callback:
        log_callback(f"Training on {device}")
        log_callback(f"Number of epochs: {num_epochs}")
        log_callback(f"Learning rate: {learning_rate}")
        log_callback("-" * 50)
    else:
        print(f"Training on {device}")
        print(f"Number of epochs: {num_epochs}")
        print(f"Learning rate: {learning_rate}")
        print("-" * 50)
    
    for epoch in range(num_epochs):
        if log_callback:
            log_callback(f"\nEpoch {epoch + 1}/{num_epochs}")
        else:
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, log_callback)
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device, log_callback)
        
        # Update learning rate
        scheduler.step(val_loss)
        
        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Log to TensorBoard
        if writer:
            writer.add_scalar('Loss/train', train_loss, epoch)
            writer.add_scalar('Loss/val', val_loss, epoch)
            writer.add_scalar('Accuracy/train', train_acc, epoch)
            writer.add_scalar('Accuracy/val', val_acc, epoch)
            writer.add_scalar('Learning_rate', optimizer.param_groups[0]['lr'], epoch)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_path = os.path.join(save_dir, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'model_type': model_type,
                'model_class': model.__class__.__name__
            }, best_model_path)
            if log_callback:
                log_callback(f"Saved best model with validation accuracy: {val_acc:.2f}%")
            else:
                print(f"Saved best model with validation accuracy: {val_acc:.2f}%")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = os.path.join(save_dir, f'checkpoint_epoch_{epoch + 1}.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'val_loss': val_loss,
                'history': history,
                'model_type': model_type,
                'model_class': model.__class__.__name__
            }, checkpoint_path)
    
    if writer:
        writer.close()
    
    if log_callback:
        log_callback("\nTraining completed!")
        log_callback(f"Best validation accuracy: {best_val_acc:.2f}%")
    else:
        print("\nTraining completed!")
        print(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    return history
