import re
from typing import Any, Dict, List


class MemoryRetriever:
    """
    Retrieve relevant memories based on the player's current input.

    This is a keyword-based retriever with source priority.
    Structured memories are preferred over raw conversation logs.
    """

    def __init__(self, max_results: int = 5):
        self.max_results = max_results

    def retrieve(self, player_input: str, memory: Dict[str, Any]) -> List[str]:
        """
        Retrieve relevant memory texts.
        """
        scored_memories = self.retrieve_with_scores(player_input, memory)

        return [
            item["text"]
            for item in scored_memories[:self.max_results]
        ]

    def retrieve_with_scores(
        self,
        player_input: str,
        memory: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant memories with source and score information.
        Useful for debugging.
        """
        query_keywords = self._extract_keywords(player_input)

        if not query_keywords:
            return []

        candidate_memories = self._collect_candidate_memories(memory)
        scored_memories = []

        for candidate in candidate_memories:
            memory_text = candidate["text"]
            source = candidate["source"]
            source_weight = candidate["source_weight"]

            keyword_score = self._score_memory(memory_text, query_keywords)

            if keyword_score > 0:
                final_score = keyword_score + source_weight

                scored_memories.append(
                    {
                        "text": memory_text,
                        "source": source,
                        "score": final_score
                    }
                )

        scored_memories.sort(key=lambda item: item["score"], reverse=True)

        return scored_memories[:self.max_results]

    def _collect_candidate_memories(self, memory: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Collect memory candidates from different memory fields.

        Source priority:
        - important_events: highest priority
        - quest_history: high priority
        - conversation_memory: lower priority
        """
        candidates = []

        important_events = memory.get("important_events", [])
        quest_history = memory.get("quest_history", [])
        conversation_memory = memory.get("conversation_memory", [])

        if isinstance(important_events, list):
            for event in important_events:
                if isinstance(event, str):
                    candidates.append(
                        {
                            "text": event,
                            "source": "important_events",
                            "source_weight": 3
                        }
                    )

        if isinstance(quest_history, list):
            for quest in quest_history:
                if isinstance(quest, str):
                    candidates.append(
                        {
                            "text": quest,
                            "source": "quest_history",
                            "source_weight": 3
                        }
                    )

        if isinstance(conversation_memory, list):
            for record in conversation_memory:
                if isinstance(record, str):
                    candidates.append(
                        {
                            "text": record,
                            "source": "conversation_memory",
                            "source_weight": 0
                        }
                    )

        return candidates

    def _extract_keywords(self, text: str) -> List[str]:
        """
        Extract simple keywords from player input.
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
            "happened"
        }

        keywords = [
            word for word in words
            if word not in stop_words and len(word) > 2
        ]

        return keywords

    def _score_memory(self, memory_text: str, query_keywords: List[str]) -> int:
        """
        Score a memory by counting how many query keywords appear in it.
        """
        normalized_memory = memory_text.lower()

        score = 0

        for keyword in query_keywords:
            if keyword in normalized_memory:
                score += 1

        return score