"""
Relevance feedback algorithms for query refinement
"""
import numpy as np
from typing import List


class RocchioRelevanceFeedback:
    """
    Rocchio algorithm for relevance feedback
    Q_new = alpha * Q_original + beta * (1/|R|) * sum(R) - gamma * (1/|NR|) * sum(NR)
    where:
    - Q_original: original query vector
    - R: set of relevant document vectors
    - NR: set of non-relevant document vectors
    - alpha, beta, gamma: weighting parameters
    """
    
    def __init__(self, alpha=1.0, beta=0.75, gamma=0.25):
        """
        Initialize Rocchio algorithm
        
        Args:
            alpha: Weight for original query (default: 1.0)
            beta: Weight for relevant documents (default: 0.75)
            gamma: Weight for non-relevant documents (default: 0.25)
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
    
    def refine_query(self, original_query: np.ndarray, 
                    relevant_features: List[np.ndarray],
                    non_relevant_features: List[np.ndarray]) -> np.ndarray:
        """
        Refine query using Rocchio algorithm
        
        Args:
            original_query: Original query feature vector
            relevant_features: List of relevant image feature vectors
            non_relevant_features: List of non-relevant image feature vectors
            
        Returns:
            Refined query feature vector
        """
        # Start with original query weighted by alpha
        refined_query = self.alpha * original_query
        
        # Add relevant documents
        if len(relevant_features) > 0:
            relevant_mean = np.mean(relevant_features, axis=0)
            refined_query += self.beta * relevant_mean
        
        # Subtract non-relevant documents
        if len(non_relevant_features) > 0:
            non_relevant_mean = np.mean(non_relevant_features, axis=0)
            refined_query -= self.gamma * non_relevant_mean
        
        # Normalize the refined query
        norm = np.linalg.norm(refined_query)
        if norm > 0:
            refined_query = refined_query / norm
        
        return refined_query
