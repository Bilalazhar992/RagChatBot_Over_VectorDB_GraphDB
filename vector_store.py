"""
Vector store wrapper around LangChain Chroma.
"""

import os
from typing import Dict, List, Any
import chromadb
from langchain_chroma import Chroma
import config
import utils
import embeddings as embedding_helper


class ChromaVectorStore:
    def __init__(self) -> None:
        os.makedirs(config.CHROMA_DB_PATH, exist_ok=True)
        self.store = None
        self._client = None

    def _get_client(self) -> chromadb.PersistentClient:
        if self._client is None:
            self._client = chromadb.PersistentClient(path=config.CHROMA_DB_PATH)
        return self._client

    def _collection_name(self, url: str) -> str:
        return f"{config.CHROMA_COLLECTION_PREFIX}{utils.generate_url_hash(url)}"

    def create_collection(self, url: str) -> str:
        name = self._collection_name(url)
        self.store = Chroma(
            collection_name=name,
            embedding_function=embedding_helper.get_embedding_model(),
            persist_directory=config.CHROMA_DB_PATH
        )
        return name

    def get_collection(self, url: str) -> str:
        name = self._collection_name(url)
        self.store = Chroma(
            collection_name=name,
            embedding_function=embedding_helper.get_embedding_model(),
            persist_directory=config.CHROMA_DB_PATH
        )
        return name

    def collection_exists(self, url: str) -> bool:
        name = self._collection_name(url)
        collections = self._get_client().list_collections()
        return any(col.name == name for col in collections)

    def delete_collection(self, url: str) -> None:
        name = self._collection_name(url)
        client = self._get_client()
        if self.collection_exists(url):
            client.delete_collection(name)
        if self.store is not None and self.store._collection.name == name:
            self.store = None

    def store_embeddings(
        self,
        chunks: List[str],
        url: str,
        metadata: Dict[str, Any] | None,  # Optional summary metadata
        metadatas: List[Dict[str, Any]] | None = None
    ) -> None:
        if self.store is None:
            self.create_collection(url)

        url_hash = utils.generate_url_hash(url)
        ids = [f"{url_hash}_{i}" for i in range(len(chunks))]

        if metadatas is None:
            metadatas = []
            safe_metadata = metadata or {}
            for i in range(len(chunks)):
                item = {
                    "url": url,
                    "chunk_index": i
                }
                # Merge any summary metadata provided (site, pages, title, domain, etc.)
                for key, value in safe_metadata.items():
                    if value is not None and key not in item:
                        item[key] = value
                metadatas.append(item)

        # LangChain's add_texts will trigger generate_embeddings internally
        # which we've set to use task_type="retrieval_document"
        self.store.add_texts(texts=chunks, metadatas=metadatas, ids=ids)

    def search_similar(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        if self.store is None:
            raise ValueError("Vector collection is not initialized")

        print(f"\nSearching for: '{query[:100]}...'")
        
        # Generate the query embedding
        query_vector = embedding_helper.generate_query_embedding(query)
        print(f"Query embedding generated: {len(query_vector)} dimensions")
        
        # Use similarity_search_by_vector with scores
        docs_with_scores = self.store.similarity_search_by_vector_with_relevance_scores(
            query_vector, k=top_k
        )
        
        # Show relevance scores for debugging
        print(f"Retrieved {len(docs_with_scores)} chunks:")
        for i, (doc, score) in enumerate(docs_with_scores, 1):
            preview = doc.page_content[:80].replace('\n', ' ')
            print(f"  {i}. Distance between query and document( smaller is good): {score:.3f} - {preview}...")
        
        return {
            "documents": [doc.page_content for doc, score in docs_with_scores],
            "metadatas": [doc.metadata for doc, score in docs_with_scores],
            "scores": [score for doc, score in docs_with_scores]
        }


_vector_store = None


def get_vector_store() -> ChromaVectorStore:
    global _vector_store
    if _vector_store is None:
        _vector_store = ChromaVectorStore()
    return _vector_store
