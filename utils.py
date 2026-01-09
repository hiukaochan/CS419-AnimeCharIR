"""
Utility functions
"""
import os
from PIL import Image


def ensure_dir(directory):
    """Ensure directory exists"""
    if not os.path.exists(directory):
        os.makedirs(directory)


def resize_image(image, max_size=512):
    """Resize image while maintaining aspect ratio"""
    if isinstance(image, Image.Image):
        width, height = image.size
        if max(width, height) > max_size:
            if width > height:
                new_width = max_size
                new_height = int(height * (max_size / width))
            else:
                new_height = max_size
                new_width = int(width * (max_size / height))
            image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    return image

