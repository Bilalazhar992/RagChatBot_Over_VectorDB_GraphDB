"""
Embeddings helper using HuggingFace Sentence Transformers (Free, runs locally).
Supports asymmetric embeddings with model-specific prefixes for better retrieval.
"""

from typing import List, Optional
from langchain_huggingface import HuggingFaceEmbeddings
import config


_embedding_model_cache = None


def _get_model_prefixes() -> tuple[str, str]:
    """
    Detect model type and return (query_prefix, document_prefix).
    
    """
    model_name = config.EMBEDDING_MODEL_NAME.lower()
    
    # E5 models - High performance, REQUIRES prefixes
    if 'e5-' in model_name or 'intfloat/e5' in model_name:
        return (config.E5_QUERY_PREFIX, config.E5_DOCUMENT_PREFIX)
    
    # BGE models - State-of-the-art English embeddings
    elif 'bge-' in model_name or 'baai/bge' in model_name:
        return (config.BGE_QUERY_PREFIX, config.BGE_DOCUMENT_PREFIX)
    
    # Instructor models - Instruction-based embeddings
    elif 'instructor' in model_name:
        return (config.INSTRUCTOR_QUERY_PREFIX, config.INSTRUCTOR_DOCUMENT_PREFIX)
    
    # Generic fallback for other models (all-MiniLM, mpnet, etc.)
    else:
        return (config.GENERIC_QUERY_PREFIX, config.GENERIC_DOCUMENT_PREFIX)


class AsymmetricEmbeddings:
    """
    Wrapper around HuggingFaceEmbeddings that adds task-specific prefixes.
    Like Gemini's RETRIEVAL_QUERY vs RETRIEVAL_DOCUMENT task types.
    """
    def __init__(self, base_model: HuggingFaceEmbeddings, query_prefix: str, doc_prefix: str):
        self.base_model = base_model
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a query with query-specific prefix (like RETRIEVAL_QUERY)"""
        prefixed_text = f"{self.query_prefix}{text}"
        return self.base_model.embed_query(prefixed_text)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents with document-specific prefix (like RETRIEVAL_DOCUMENT)"""
        prefixed_texts = [f"{self.doc_prefix}{text}" for text in texts]
        return self.base_model.embed_documents(prefixed_texts)


def get_embedding_model():
    """
    Returns an embedding model instance with asymmetric prefix support.
    Caches the instance to avoid redundant initializations.
    This model runs locally and is completely free!
    """
    global _embedding_model_cache
    
    if _embedding_model_cache is None:
        # Create base HuggingFace model
        base_model = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL_NAME,
            model_kwargs={'device': 'cpu'},  # Use 'cuda' if you have GPU
            encode_kwargs={'normalize_embeddings': True}  # Important for similarity search
        )
        
        # Wrap with asymmetric embeddings if enabled
        if getattr(config, 'USE_ASYMMETRIC_EMBEDDINGS', True):
            query_prefix, doc_prefix = _get_model_prefixes()
            print(f"\n🎯 Asymmetric Embeddings Enabled:")
            print(f"   Model: {config.EMBEDDING_MODEL_NAME}")
            print(f"   Query prefix: '{query_prefix}'")
            print(f"   Document prefix: '{doc_prefix}'")
            _embedding_model_cache = AsymmetricEmbeddings(base_model, query_prefix, doc_prefix)
        else:
            _embedding_model_cache = base_model
    
    return _embedding_model_cache

def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for a list of documents (with document prefix)"""
    return get_embedding_model().embed_documents(texts)

def generate_query_embedding(text: str) -> List[float]:
    """Generate embedding for a query (with query prefix)"""
    return get_embedding_model().embed_query(text)
