#!/usr/bin/env python3
"""
FAISS Vector Store for Menstrual Health Analysis
===============================================

High-performance vector similarity search using FAISS for medical case retrieval.
Replaces ChromaDB with faster, more efficient vector operations.
"""

import os
import pickle
import numpy as np
import faiss
from typing import List, Dict, Any, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

class FAISSVectorStore:
    """
    FAISS-based vector store for efficient similarity search on medical embeddings
    """
    
    def __init__(self, index_path: str = "data/FAISS", index_file: str = "faiss_index.bin", 
                 documents_file: str = "original_texts.pkl"):
        """
        Initialize FAISS vector store
        
        Args:
            index_path: Path to FAISS index directory
            index_file: Name of FAISS index file
            documents_file: Name of documents pickle file
        """
        self.index_path = index_path
        self.index_file = os.path.join(index_path, index_file)
        self.documents_file = os.path.join(index_path, documents_file)
        
        # FAISS components
        self.index = None
        self.documents = None
        self.vector_dimension = None
        self.total_vectors = 0
        
        # Status
        self.is_loaded = False
        
    def load_index(self) -> bool:
        """
        Load FAISS index and document content from disk
        
        Returns:
            bool: True if loading successful, False otherwise
        """
        try:
            logger.info(f"Loading FAISS index from {self.index_file}")
            
            # Check if files exist
            if not os.path.exists(self.index_file):
                logger.error(f"FAISS index file not found: {self.index_file}")
                return False
                
            if not os.path.exists(self.documents_file):
                logger.error(f"Documents file not found: {self.documents_file}")
                return False
            
            # Load FAISS index
            self.index = faiss.read_index(self.index_file)
            self.total_vectors = self.index.ntotal
            self.vector_dimension = self.index.d
            
            logger.info(f"✅ FAISS index loaded: {self.total_vectors} vectors, {self.vector_dimension}D")
            
            # Load documents
            with open(self.documents_file, 'rb') as f:
                self.documents = pickle.load(f)
            
            logger.info(f"✅ Documents loaded: {len(self.documents)} text records")
            
            # Validate consistency
            if len(self.documents) != self.total_vectors:
                logger.warning(f"Mismatch: {len(self.documents)} documents vs {self.total_vectors} vectors")
            
            self.is_loaded = True
            return True
            
        except Exception as e:
            logger.error(f"Failed to load FAISS index: {e}")
            return False
    
    def search(self, query_embedding: np.ndarray, n_results: int = 10, 
               return_distances: bool = True) -> List[Dict[str, Any]]:
        """
        Perform similarity search using FAISS
        
        Args:
            query_embedding: Query vector (1D numpy array)
            n_results: Number of results to return
            return_distances: Whether to include distance scores
            
        Returns:
            List of dictionaries containing search results
        """
        if not self.is_loaded:
            logger.error("FAISS index not loaded. Call load_index() first.")
            return []
        
        try:
            # Ensure query embedding is 2D for FAISS
            if query_embedding.ndim == 1:
                query_embedding = query_embedding.reshape(1, -1)
            
            # Validate dimensions
            if query_embedding.shape[1] != self.vector_dimension:
                logger.error(f"Query embedding dimension {query_embedding.shape[1]} != index dimension {self.vector_dimension}")
                return []
            
            # Perform search
            distances, indices = self.index.search(query_embedding, n_results)
            
            # Format results
            results = []
            for i in range(len(indices[0])):
                idx = indices[0][i]
                distance = distances[0][i]
                
                # Skip invalid indices
                if idx == -1 or idx >= len(self.documents):
                    continue
                
                # Calculate similarity (inverse of distance)
                # FAISS uses L2 distance, convert to similarity score
                # For BioBERT embeddings, distances typically range from 30-100
                # Lower distance = higher similarity
                if distance > 100:  # Very high distance indicates poor match
                    similarity = 0.001  # Very low but non-zero
                else:
                    # Scale distance to [0.001, 1.0] range
                    # Best matches (distance ~30) get similarity ~0.7
                    # Worst matches (distance ~100) get similarity ~0.001
                    similarity = max(0.001, 1.0 - (distance / 100.0) * 0.999)
                
                result = {
                    'document': self.documents[idx],
                    'similarity': similarity,
                    'distance': float(distance),
                    'index': int(idx),
                    'metadata': {}  # Can be extended if metadata is available
                }
                
                results.append(result)
            
            logger.debug(f"FAISS search returned {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"FAISS search failed: {e}")
            return []
    
    def get_document_by_index(self, idx: int) -> Optional[str]:
        """
        Get document text by index
        
        Args:
            idx: Document index
            
        Returns:
            Document text or None if not found
        """
        if not self.is_loaded:
            logger.error("FAISS index not loaded")
            return None
            
        if 0 <= idx < len(self.documents):
            return self.documents[idx]
        else:
            logger.warning(f"Invalid document index: {idx}")
            return None
    
    def get_stats(self) -> Dict[str, Any]:
        """
        Get vector store statistics
        
        Returns:
            Dictionary with store statistics
        """
        if not self.is_loaded:
            return {
                'loaded': False,
                'error': 'Index not loaded'
            }
        
        return {
            'loaded': True,
            'total_vectors': self.total_vectors,
            'vector_dimension': self.vector_dimension,
            'total_documents': len(self.documents) if self.documents else 0,
            'index_file': self.index_file,
            'documents_file': self.documents_file,
            'index_type': type(self.index).__name__
        }
    
    def batch_search(self, query_embeddings: np.ndarray, n_results: int = 10) -> List[List[Dict[str, Any]]]:
        """
        Perform batch similarity search for multiple queries
        
        Args:
            query_embeddings: 2D numpy array of query vectors
            n_results: Number of results per query
            
        Returns:
            List of result lists (one per query)
        """
        if not self.is_loaded:
            logger.error("FAISS index not loaded")
            return []
        
        try:
            # Perform batch search
            distances, indices = self.index.search(query_embeddings, n_results)
            
            # Format results for each query
            all_results = []
            for query_idx in range(len(query_embeddings)):
                query_results = []
                
                for i in range(len(indices[query_idx])):
                    idx = indices[query_idx][i]
                    distance = distances[query_idx][i]
                    
                    if idx == -1 or idx >= len(self.documents):
                        continue
                    
                    # Calculate similarity
                    if distance > 10:
                        similarity = 0.001
                    else:
                        similarity = max(0.001, 1 - (distance / 10))
                    
                    result = {
                        'document': self.documents[idx],
                        'similarity': similarity,
                        'distance': float(distance),
                        'index': int(idx),
                        'metadata': {}
                    }
                    
                    query_results.append(result)
                
                all_results.append(query_results)
            
            return all_results
            
        except Exception as e:
            logger.error(f"FAISS batch search failed: {e}")
            return []
    
    def __str__(self) -> str:
        """String representation of the vector store"""
        if self.is_loaded:
            return f"FAISSVectorStore(vectors={self.total_vectors}, dim={self.vector_dimension}, loaded=True)"
        else:
            return f"FAISSVectorStore(loaded=False)"
    
    def __repr__(self) -> str:
        """Detailed representation"""
        return self.__str__()


def test_faiss_store():
    """Test function for FAISS vector store"""
    print("🧪 Testing FAISS Vector Store")
    print("=" * 40)
    
    try:
        # Initialize store
        store = FAISSVectorStore()
        print(f"Store initialized: {store}")
        
        # Load index
        if store.load_index():
            print("✅ Index loaded successfully")
            
            # Get stats
            stats = store.get_stats()
            print(f"📊 Stats: {stats}")
            
            # Test search with a sample embedding
            print("\n🔍 Testing search...")
            # Create a random query vector with correct dimensions
            query_vector = np.random.random((1, store.vector_dimension)).astype(np.float32)
            
            results = store.search(query_vector, n_results=3)
            print(f"Found {len(results)} results")
            
            for i, result in enumerate(results, 1):
                print(f"Result {i}: similarity={result['similarity']:.3f}, distance={result['distance']:.2f}")
                print(f"  {result['document'][:100]}...")
            
        else:
            print("❌ Failed to load index")
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_faiss_store()