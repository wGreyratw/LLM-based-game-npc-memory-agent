import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sentence_transformers import SentenceTransformer


class WorldEmbeddingRetriever:
    """
    Retrieve relevant world knowledge using sentence embeddings.

    This retriever loads world knowledge files, splits them into chunks,
    encodes all chunks into embeddings, and retrieves the most semantically
    relevant chunks for a query.
    """

    def __init__(
        self,
        knowledge_dir: str = "data/world_knowledge",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_results: int = 5,
    ):
        self.knowledge_dir = Path(knowledge_dir)
        self.model_name = model_name
        self.max_results = max_results

        self.model = SentenceTransformer(model_name)
        self.knowledge_chunks = self._load_knowledge_chunks()
        self.chunk_embeddings = self._encode_chunks()

    def retrieve(self, query: str) -> List[str]:
        """
        Retrieve relevant world knowledge texts.
        """
        scored_chunks = self.retrieve_with_scores(query)

        return [
            str(item["text"])
            for item in scored_chunks[:self.max_results]
        ]

    def retrieve_with_scores(self, query: str) -> List[Dict[str, Any]]:
        """
        Retrieve relevant world knowledge chunks with source and similarity score.
        """
        if not query.strip():
            return []

        if not self.knowledge_chunks:
            return []

        query_embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        similarities = np.dot(self.chunk_embeddings, query_embedding)

        scored_chunks = []

        for index, similarity in enumerate(similarities):
            chunk = self.knowledge_chunks[index]

            scored_chunks.append(
                {
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "score": float(similarity),
                }
            )

        scored_chunks.sort(key=lambda item: item["score"], reverse=True)

        return scored_chunks[:self.max_results]

    def _load_knowledge_chunks(self) -> List[Dict[str, str]]:
        """
        Load markdown files and split them into chunks.
        """
        chunks = []

        if not self.knowledge_dir.exists():
            return chunks

        for file_path in self.knowledge_dir.glob("*.md"):
            text = file_path.read_text(encoding="utf-8")
            file_chunks = self._split_into_chunks(text)

            for chunk in file_chunks:
                chunks.append(
                    {
                        "source": file_path.name,
                        "text": chunk,
                    }
                )

        return chunks

    def _split_into_chunks(self, text: str) -> List[str]:
        """
        Split a markdown document into small knowledge chunks.

        This simple version splits by blank lines.
        """
        raw_chunks = re.split(r"\n\s*\n", text)

        chunks = [
            chunk.strip()
            for chunk in raw_chunks
            if chunk.strip()
        ]

        return chunks

    def _encode_chunks(self) -> np.ndarray:
        """
        Encode all knowledge chunks into normalized embeddings.
        """
        if not self.knowledge_chunks:
            return np.array([])

        texts = [
            chunk["text"]
            for chunk in self.knowledge_chunks
        ]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        return embeddings