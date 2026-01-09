"""
Feature extraction using CLIP model for both image and text queries
"""
import os
# Fix OpenMP duplicate library error on macOS
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import numpy as np
from tqdm import tqdm


class CLIPFeatureExtractor:
    def __init__(self, model_name="openai/clip-vit-base-patch32", device=None):
        """
        Initialize CLIP feature extractor
        
        Args:
            model_name: Hugging Face model name for CLIP
            device: torch device (cuda/cpu), auto-detected if None
        """
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading CLIP model on {self.device}...")
        
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        
        print("CLIP model loaded successfully")
    
    def extract_image_features(self, images, batch_size=32):
        """
        Extract features from a list of images
        
        Args:
            images: List of PIL Images
            batch_size: Batch size for processing
            
        Returns:
            numpy array of features (n_images, feature_dim)
        """
        features_list = []
        
        with torch.no_grad():
            for i in tqdm(range(0, len(images), batch_size), desc="Extracting features"):
                batch_images = images[i:i+batch_size]
                
                # Process images
                inputs = self.processor(images=batch_images, return_tensors="pt", padding=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                # Extract features
                image_features = self.model.get_image_features(**inputs)
                
                # Normalize features
                image_features = F.normalize(image_features, p=2, dim=1)
                
                features_list.append(image_features.cpu().numpy())
        
        return np.vstack(features_list)
    
    def extract_image_feature(self, image):
        """
        Extract features from a single image
        
        Args:
            image: PIL Image
            
        Returns:
            numpy array of features (feature_dim,)
        """
        with torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            image_features = self.model.get_image_features(**inputs)
            image_features = F.normalize(image_features, p=2, dim=1)
            
            return image_features.cpu().numpy()[0]
    
    def extract_text_features(self, text):
        """
        Extract features from text query
        
        Args:
            text: String text query
            
        Returns:
            numpy array of features (feature_dim,)
        """
        with torch.no_grad():
            inputs = self.processor(text=text, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            text_features = self.model.get_text_features(**inputs)
            text_features = F.normalize(text_features, p=2, dim=1)
            
            return text_features.cpu().numpy()[0]

