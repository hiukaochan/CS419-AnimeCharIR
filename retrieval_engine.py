"""
Image retrieval engine with similarity search
"""
import os
# Fix OpenMP duplicate library error on macOS
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import numpy as np
import faiss
from typing import List
import pickle


class RetrievalEngine:
    def __init__(self, feature_dim=512):
        """
        Initialize retrieval engine
        
        Args:
            feature_dim: Dimension of feature vectors
        """
        self.feature_dim = feature_dim
        self.index = None
        self.images = []
        self.image_paths = []
        self.features = None
        self.is_built = False
    
    def build_index(self, features, images, image_paths):
        """
        Build FAISS index from features
        
        Args:
            features: numpy array of features (n_images, feature_dim)
            images: List of PIL Images
            image_paths: List of image paths/identifiers
        """
        self.features = features
        self.images = images
        self.image_paths = image_paths
        
        # Normalize features for cosine similarity
        features_normalized = features / np.linalg.norm(features, axis=1, keepdims=True)
        features_normalized = features_normalized.astype('float32')
        
        # Use flat index (stable and reliable)
        self.index = faiss.IndexFlatL2(self.feature_dim)
        print("Building Flat index...")
        
        self.index.add(features_normalized)
        
        self.is_built = True
        print(f"Index built with {self.index.ntotal} vectors")
    
    def search(self, query_features, k=10, rerank=True, rerank_k=None):
        """
        Search for similar images with optional re-ranking
        
        Args:
            query_features: numpy array of query features (feature_dim,)
            k: Number of results to return
            rerank: Whether to apply re-ranking (default: True)
            rerank_k: Number of candidates for re-ranking (default: k*3)
            
        Returns:
            List of (image_idx, distance) tuples, sorted by similarity
        """
        if not self.is_built:
            raise ValueError("Index not built. Call build_index() first.")
        
        # Normalize query features
        query_normalized = query_features / np.linalg.norm(query_features)
        query_normalized = query_normalized.reshape(1, -1).astype('float32')
        
        # Determine search k (get more candidates if re-ranking)
        search_k = k * 3 if rerank and rerank_k is None else (rerank_k if rerank else k)
        search_k = min(search_k, self.index.ntotal)
        
        # Initial search
        distances, indices = self.index.search(query_normalized, search_k)
        
        # Re-ranking for better results
        if rerank and search_k > k:
            results = self._rerank(query_normalized[0], indices[0], distances[0], k)
        else:
            # Return top k results
            results = [(int(idx), float(dist)) for idx, dist in zip(indices[0][:k], distances[0][:k])]
        
        return results
    
    def _rerank(self, query_vector, candidate_indices, candidate_distances, k):
        """
        Re-rank candidates using multiple similarity measures
        
        Args:
            query_vector: Normalized query feature vector
            candidate_indices: Array of candidate indices
            candidate_distances: Array of candidate distances
            k: Number of final results
            
        Returns:
            List of (image_idx, distance) tuples, re-ranked
        """
        if len(candidate_indices) == 0:
            return []
        
        # Get candidate features
        candidate_features = self.features[candidate_indices]
        
        # Normalize candidate features
        candidate_features_norm = candidate_features / np.linalg.norm(candidate_features, axis=1, keepdims=True)
        
        # Multiple similarity measures
        similarities = []
        
        for i, feat in enumerate(candidate_features_norm):
            # Cosine similarity (1 - normalized L2 distance)
            cosine_sim = np.dot(query_vector, feat)
            
            # Combine with original distance (weighted)
            # Lower distance = better, so we use inverse
            distance_score = 1.0 / (1.0 + candidate_distances[i])
            
            # Combined score (weighted average)
            combined_score = 0.7 * cosine_sim + 0.3 * distance_score
            
            similarities.append((candidate_indices[i], combined_score))
        
        # Sort by combined score (higher is better)
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Convert back to distance format (lower is better)
        results = [(int(idx), float(1.0 - score)) for idx, score in similarities[:k]]
        
        return results
    
    def get_image(self, idx):
        """Get image by index"""
        if idx < len(self.images):
            return self.images[idx], self.image_paths[idx]
        return None, None
    
    def save(self, filepath):
        """Save the index and metadata"""
        save_dir = os.path.dirname(filepath)
        if save_dir and not os.path.exists(save_dir):
            os.makedirs(save_dir)
        
        # Save FAISS index
        faiss.write_index(self.index, filepath + ".index")
        
        # Save metadata
        metadata = {
            'feature_dim': self.feature_dim,
            'image_paths': self.image_paths,
            'features': self.features
        }
        
        with open(filepath + ".meta", 'wb') as f:
            pickle.dump(metadata, f)
        
        # Note: We don't save images themselves, they should be reloaded from dataset
    
    def load(self, filepath, images):
        """Load the index and metadata"""
        # Load FAISS index
        self.index = faiss.read_index(filepath + ".index")
        
        # Load metadata
        with open(filepath + ".meta", 'rb') as f:
            metadata = pickle.load(f)
        
        self.feature_dim = metadata['feature_dim']
        self.image_paths = metadata['image_paths']
        self.features = metadata['features']
        self.images = images
        
        self.is_built = True
        print(f"Index loaded with {self.index.ntotal} vectors")

