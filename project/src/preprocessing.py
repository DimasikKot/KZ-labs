import cv2
import numpy as np
import torch
from PIL import Image


def preprocess_face(image, target_size=(48, 48)):
    """
    Preprocess a face image for emotion recognition.
    
    Args:
        image: Input image (numpy array or PIL Image)
        target_size: Target size for the output image
    
    Returns:
        Preprocessed image tensor
    """
    # Convert to numpy array if PIL Image
    if isinstance(image, Image.Image):
        image = np.array(image)
    
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    # Resize to target size
    image = cv2.resize(image, target_size)
    
    # Normalize to [0, 1]
    image = image.astype(np.float32) / 255.0
    
    # Normalize to [-1, 1]
    image = (image - 0.5) / 0.5
    
    # Add channel dimension and convert to tensor
    image = torch.from_numpy(image).unsqueeze(0)
    
    return image


def denormalize_image(tensor):
    """
    Denormalize an image tensor for visualization.
    
    Args:
        tensor: Normalized image tensor
    
    Returns:
        Denormalized numpy array
    """
    # Convert to numpy
    image = tensor.squeeze().cpu().numpy()
    
    # Denormalize from [-1, 1] to [0, 1]
    image = (image * 0.5) + 0.5
    
    # Scale to [0, 255]
    image = (image * 255).astype(np.uint8)
    
    return image


def apply_histogram_equalization(image):
    """
    Apply histogram equalization to improve contrast.
    
    Args:
        image: Grayscale image
    
    Returns:
        Equalized image
    """
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    return cv2.equalizeHist(image)


def detect_face(image):
    """
    Detect faces in an image using OpenCV Haar Cascade.
    
    Args:
        image: Input image
    
    Returns:
        List of face bounding boxes (x, y, w, h)
    """
    # Load Haar Cascade classifier
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )
    
    return faces


def extract_face(image, bbox, padding=0.2):
    """
    Extract and optionally pad a face from an image.
    
    Args:
        image: Input image
        bbox: Face bounding box (x, y, w, h)
        padding: Padding ratio around the face
    
    Returns:
        Extracted face image
    """
    x, y, w, h = bbox
    
    # Add padding
    pad_x = int(w * padding)
    pad_y = int(h * padding)
    
    x_start = max(0, x - pad_x)
    y_start = max(0, y - pad_y)
    x_end = min(image.shape[1], x + w + pad_x)
    y_end = min(image.shape[0], y + h + pad_y)
    
    # Extract face
    face = image[y_start:y_end, x_start:x_end]
    
    return face
