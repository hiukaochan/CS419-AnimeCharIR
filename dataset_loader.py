"""
Dataset loader for anime characters dataset
"""
import os
import json
from datasets import load_dataset
from PIL import Image
import numpy as np
from tqdm import tqdm


class AnimeDatasetLoader:
    def __init__(self, dataset_name="adi2606/Anime_Characters", cache_dir="./data", local_path=None):
        """
        Initialize dataset loader
        
        Args:
            dataset_name: Hugging Face dataset name
            cache_dir: Cache directory
            local_path: Local path to dataset folder (if None, loads from Hugging Face)
        """
        self.dataset_name = dataset_name
        self.cache_dir = cache_dir
        self.local_path = local_path or os.path.join(cache_dir, "Anime_Characters")
        self.dataset = None
        self.images = []
        self.image_paths = []
        self.use_local = False
        
    def load_dataset(self):
        """Load the dataset from local path or Hugging Face"""
        # Check if local dataset exists
        json_path = os.path.join(self.local_path, "anime_characters_dataset.json")
        if os.path.exists(json_path):
            print(f"Loading dataset from local path: {self.local_path}")
            self.use_local = True
            # Load JSON file directly
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.dataset = data
        else:
            print(f"Loading dataset from Hugging Face: {self.dataset_name}")
            self.use_local = False
            self.dataset = load_dataset(self.dataset_name, split="train")
        
        dataset_len = len(self.dataset) if isinstance(self.dataset, list) else len(self.dataset)
        print(f"Dataset loaded: {dataset_len} entries")
        return self.dataset
    
    def prepare_images(self, max_images=None):
        """Prepare images from the dataset"""
        if self.dataset is None:
            self.load_dataset()
        
        self.images = []
        self.image_paths = []
        
        # Limit number of images if specified
        dataset_subset = self.dataset
        if max_images:
            if isinstance(self.dataset, list):
                dataset_subset = self.dataset[:min(max_images, len(self.dataset))]
            else:
                dataset_subset = self.dataset.select(range(min(max_images, len(self.dataset))))
        
        dataset_len = len(dataset_subset) if isinstance(dataset_subset, list) else len(dataset_subset)
        print(f"Preparing {dataset_len} images...")
        
        for idx, item in enumerate(tqdm(dataset_subset)):
            try:
                image = None
                
                if self.use_local:
                    # Load from local JSON structure
                    if 'image_path' in item:
                        image_path = os.path.join(self.local_path, item['image_path'])
                        if os.path.exists(image_path):
                            image = Image.open(image_path).convert('RGB')
                            self.image_paths.append(image_path)
                        else:
                            print(f"Warning: Image not found at {image_path}")
                            continue
                    else:
                        continue
                else:
                    # Load from Hugging Face dataset
                    if 'image' in item:
                        image = item['image']
                        if isinstance(image, Image.Image):
                            self.images.append(image)
                            self.image_paths.append(f"dataset_image_{idx}")
                        else:
                            # If it's a path, load it
                            if isinstance(image, str):
                                img = Image.open(image).convert('RGB')
                                self.images.append(img)
                                self.image_paths.append(image)
                    elif 'img' in item:
                        image = item['img']
                        if isinstance(image, Image.Image):
                            self.images.append(image)
                            self.image_paths.append(f"dataset_image_{idx}")
                    else:
                        # Try to find image field
                        for key in item.keys():
                            if isinstance(item[key], Image.Image):
                                image = item[key]
                                self.images.append(image)
                                self.image_paths.append(f"dataset_image_{idx}")
                                break
                
                if image and self.use_local:
                    self.images.append(image)
                    
            except Exception as e:
                print(f"Error processing image {idx}: {e}")
                continue
        
        print(f"Successfully prepared {len(self.images)} images")
        return self.images, self.image_paths
    
    def get_image(self, idx):
        """Get image by index"""
        if idx < len(self.images):
            return self.images[idx]
        return None
    
    def get_all_images(self):
        """Get all images"""
        return self.images, self.image_paths

