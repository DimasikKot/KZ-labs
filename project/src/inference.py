import cv2
import numpy as np
import torch
from PIL import Image

from .model import get_model
from .preprocessing import detect_face, extract_face, preprocess_face


class EmotionRecognizer:
    """Emotion recognition class for inference."""
    
    EMOTIONS = {
        0: 'angry',
        1: 'disgust',
        2: 'fear',
        3: 'happy',
        4: 'sad',
        5: 'surprise',
        6: 'neutral'
    }
    
    EMOTIONS_RU = {
        0: 'Злость',
        1: 'Отвращение',
        2: 'Страх',
        3: 'Радость',
        4: 'Грусть',
        5: 'Удивление',
        6: 'Спокойствие'
    }
    
    def __init__(self, model_path, model_type=None, device='cpu'):
        """
        Args:
            model_path: Path to the trained model checkpoint
            model_type: Type of model to load ('standard', 'lite', 'resnet18', etc.)
                       If None, will try to load from checkpoint
            device: Device to run inference on ('cpu' or 'cuda')
        """
        self.device = device
        self.model_type = model_type
        self.model = self._load_model(model_path)
        
    def _load_model(self, model_path):
        """Load the trained model."""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Try to get model_type from checkpoint if not provided
        if self.model_type is None:
            self.model_type = checkpoint.get('model_type', 'standard')
        
        model = get_model(model_type=self.model_type, num_classes=7)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(self.device)
        model.eval()
        return model
    
    def predict(self, image):
        """
        Predict emotion from a face image.
        
        Args:
            image: Input image (numpy array or PIL Image)
        
        Returns:
            Dictionary with predicted emotion and confidence scores
        """
        # Preprocess image
        input_tensor = preprocess_face(image).unsqueeze(0).to(self.device)
        
        # Run inference
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        # Get results
        predicted_idx = predicted.item()
        confidence_value = confidence.item()
        
        # Get all probabilities
        all_probs = probabilities.cpu().numpy()[0]
        
        # Create result dictionary
        result = {
            'emotion': self.EMOTIONS[predicted_idx],
            'emotion_ru': self.EMOTIONS_RU[predicted_idx],
            'emotion_idx': predicted_idx,
            'confidence': confidence_value * 100,
            'all_probabilities': {
                self.EMOTIONS_RU[i]: all_probs[i] * 100
                for i in range(len(all_probs))
            }
        }
        
        return result
    
    def predict_from_image_path(self, image_path):
        """
        Predict emotion from an image file.
        
        Args:
            image_path: Path to the image file
        
        Returns:
            Dictionary with predicted emotion and confidence scores
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.predict(image)
    
    def predict_with_face_detection(self, image):
        """
        Detect faces and predict emotions for each face.
        
        Args:
            image: Input image (numpy array or PIL Image)
        
        Returns:
            List of dictionaries with face bbox and emotion prediction
        """
        # Convert to numpy array if PIL Image
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Convert to BGR for OpenCV
        if len(image.shape) == 3:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image
        
        # Detect faces
        faces = detect_face(image_bgr)
        
        if len(faces) == 0:
            return []
        
        results = []
        for face in faces:
            # Extract face
            face_image = extract_face(image, face)
            
            # Predict emotion
            prediction = self.predict(face_image)
            
            # Add face bbox to result
            prediction['face_bbox'] = face
            results.append(prediction)
        
        return results
    
    def predict_from_image_path_with_detection(self, image_path):
        """
        Detect faces and predict emotions from an image file.
        
        Args:
            image_path: Path to the image file
        
        Returns:
            List of dictionaries with face bbox and emotion prediction
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image from {image_path}")
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return self.predict_with_face_detection(image)
