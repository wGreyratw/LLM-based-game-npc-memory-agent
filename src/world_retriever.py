import re
from pathlib import Path
from typing import Any, Dict, List


class WorldRetriever:
    """
    Retrieve relevant world knowledge based on the player's current input.

    This is a keyword-based world knowledge retriever.
    Later, it can be upgraded to embedding-based retrieval.
    """

    def __init__(self, knowledge_dir: str = "data/world_knowledge", max_results: int = 5):
        self.knowledge_dir = Path(knowledge_dir)
        self.max_results = max_results
        self.knowledge_chunks = self._load_knowledge_chunks()

    def retrieve(self, query: str) -> List[str]:
        """
        Retrieve relevant world knowledge chunks.
        """
        scored_chunks = self.retrieve_with_scores(query)

        return [
            item["text"]
            for item in scored_chunks[:self.max_results]
        ]

    def retrieve_with_scores(self, query: str) -> List[Dict[str, Any]]:
        """
        Retrieve relevant world knowledge chunks with score and source information.
        """
        query_keywords = self._extract_keywords(query)

        if not query_keywords:
            return []

        scored_chunks = []

        for chunk in self.knowledge_chunks:
            score = self._score_text(chunk["text"], query_keywords)

            if score > 0:
                scored_chunks.append(
                    {
                        "text": chunk["text"],
                        "source": chunk["source"],
                        "score": score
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
                        "text": chunk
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

    def _extract_keywords(self, text: str) -> List[str]:
        """
        Extract simple English keywords from query.
        """
        words = re.findall(r"[a-zA-Z]+", text.lower())

        stop_words = {
            "i", "you", "he", "she", "it", "we", "they",
            "me", "my", "your", "his", "her", "our", "their",
            "a", "an", "the",
            "is", "am", "are", "was", "were", "be", "been",
            "do", "does", "did",
            "to", "of", "in", "on", "at", "for", "with", "from",
            "and", "or", "but",
            "what", "who", "where", "when", "why", "how",
            "about", "remember", "know", "tell", "say",
            "can", "could", "would", "should",
            "there", "here", "near", "find"
        }

        keywords = [
            word for word in words
            if word not in stop_words and len(word) > 2
        ]

        return keywords

    def _score_text(self, text: str, query_keywords: List[str]) -> int:
        """
        Score one knowledge chunk by keyword matching.
        """
        normalized_text = text.lower()

        score = 0

        for keyword in query_keywords:
            if keyword in normalized_text:
                score += 1

        return score