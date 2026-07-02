import json
from pathlib import Path
from typing import Any, Dict


class MemoryManager:
    """
    Manage NPC memory stored in a JSON file.
    """

    def __init__(self, memory_path: str = "data/memory.json"):
        self.memory_path = Path(memory_path)

    def load_memory(self) -> Dict[str, Any]:
        """
        Load memory from the JSON file.
        If the file does not exist, return an empty default memory.
        """
        if not self.memory_path.exists():
            return self._default_memory()

        with open(self.memory_path, "r", encoding="utf-8") as file:
            memory = json.load(file)

        return self._ensure_memory_schema(memory)

    def save_memory(self, memory: Dict[str, Any]) -> None:
        """
        Save memory to the JSON file.
        """
        memory = self._ensure_memory_schema(memory)

        with open(self.memory_path, "w", encoding="utf-8") as file:
            json.dump(memory, file, ensure_ascii=False, indent=2)

    def reset_memory(self) -> None:
        """
        Reset memory.json to the default memory structure.
        """
        self.save_memory(self._default_memory())

    def add_conversation_memory(self, new_memory: str) -> None:
        """
        Add one new memory item to conversation_memory.
        Keep only the latest 30 conversation records.
        """
        memory = self.load_memory()

        if new_memory:
            memory["conversation_memory"].append(new_memory)

        max_conversation_records = 30
        memory["conversation_memory"] = memory["conversation_memory"][-max_conversation_records:]

        self.save_memory(memory)

    def update_player_profile(self, key: str, value: str) -> None:
        """
        Update player profile information.
        Allowed keys: name, role, weapon, weapon_status
        """
        memory = self.load_memory()

        if key in memory["player_profile"] and value:
            memory["player_profile"][key] = self._clean_text(value)

        self.save_memory(memory)

    def add_important_event(self, event: str) -> None:
        """
        Add one important event if it does not already exist.
        """
        memory = self.load_memory()
        cleaned_event = self._clean_text(event)

        if cleaned_event and not self._is_duplicate_text(
            cleaned_event,
            memory["important_events"]
        ):
            memory["important_events"].append(cleaned_event)

        self.save_memory(memory)

    def update_quest_state(self, key: str, value: str) -> None:
        """
        Update quest state information.
        Allowed keys: current_goal, status, related_location, related_npc
        """
        memory = self.load_memory()

        if key in memory["quest_state"] and value:
            memory["quest_state"][key] = self._clean_text(value)

        self.save_memory(memory)

    def add_quest_history(self, quest: str) -> None:
        """
        Add one completed quest to quest_history if it does not already exist.
        """
        memory = self.load_memory()
        cleaned_quest = self._clean_text(quest)

        if cleaned_quest and not self._is_duplicate_text(
            cleaned_quest,
            memory["quest_history"]
        ):
            memory["quest_history"].append(cleaned_quest)

        self.save_memory(memory)

    def update_npc_relationship(
        self,
        npc_id: str,
        trust_delta: int = 0,
        attitude: str = ""
    ) -> None:
        """
        Update relationship between an NPC and the player.

        trust_delta:
        - positive value increases trust
        - negative value decreases trust

        attitude:
        - optional text label, such as neutral, friendly, protective, annoyed, clingy
        """
        memory = self.load_memory()

        if npc_id not in memory["npc_relationships"]:
            memory["npc_relationships"][npc_id] = {
                "trust": 0,
                "attitude": "neutral"
            }

        relationship = memory["npc_relationships"][npc_id]

        current_trust = relationship.get("trust", 0)

        if not isinstance(current_trust, int):
            current_trust = 0

        new_trust = current_trust + trust_delta
        new_trust = max(-100, min(100, new_trust))

        relationship["trust"] = new_trust

        if attitude:
            relationship["attitude"] = self._clean_text(attitude)

        self.save_memory(memory)


    def apply_extracted_memory(self, extracted_memory: Dict[str, Any]) -> None:
        """
        Keep this function for the old structured extraction version.
        In Version 0.4, main.py mainly uses ToolPlanner + ToolExecutor instead.
        """
        memory = self.load_memory()

        player_profile = extracted_memory.get("player_profile", {})
        important_events = extracted_memory.get("important_events", [])
        quest_state = extracted_memory.get("quest_state", {})
        quest_history = extracted_memory.get("quest_history", [])

        if isinstance(player_profile, dict):
            for key, value in player_profile.items():
                if key in memory["player_profile"] and value:
                    memory["player_profile"][key] = self._clean_text(str(value))

        if isinstance(important_events, list):
            for event in important_events:
                if isinstance(event, str):
                    cleaned_event = self._clean_text(event)
                    if cleaned_event and not self._is_duplicate_text(
                        cleaned_event,
                        memory["important_events"]
                    ):
                        memory["important_events"].append(cleaned_event)

        if isinstance(quest_state, dict):
            for key, value in quest_state.items():
                if key in memory["quest_state"] and value:
                    memory["quest_state"][key] = self._clean_text(str(value))

        if isinstance(quest_history, list):
            for quest in quest_history:
                if isinstance(quest, str):
                    cleaned_quest = self._clean_text(quest)
                    if cleaned_quest and not self._is_duplicate_text(
                        cleaned_quest,
                        memory["quest_history"]
                    ):
                        memory["quest_history"].append(cleaned_quest)

        self.save_memory(memory)

    @staticmethod
    def _default_memory() -> Dict[str, Any]:
        """
        Default memory structure.
        """
        return {
            "player_profile": {
                "name": "",
                "role": "",
                "weapon": "",
                "weapon_status": ""
            },
            "conversation_memory": [],
            "important_events": [],
            "quest_state": {
                "current_goal": "",
                "status": "",
                "related_location": "",
                "related_npc": ""
            },
            "quest_history": [],
            "npc_relationships": {}
        }

    def _ensure_memory_schema(self, memory: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ensure memory always has the required fields.
        This prevents errors when old memory.json does not contain new fields.
        """
        default_memory = self._default_memory()

        if "player_profile" not in memory or not isinstance(memory["player_profile"], dict):
            memory["player_profile"] = default_memory["player_profile"]

        for key, default_value in default_memory["player_profile"].items():
            memory["player_profile"].setdefault(key, default_value)

        if "conversation_memory" not in memory or not isinstance(memory["conversation_memory"], list):
            memory["conversation_memory"] = []

        if "important_events" not in memory or not isinstance(memory["important_events"], list):
            memory["important_events"] = []

        if "quest_state" not in memory or not isinstance(memory["quest_state"], dict):
            memory["quest_state"] = default_memory["quest_state"]

        for key, default_value in default_memory["quest_state"].items():
            memory["quest_state"].setdefault(key, default_value)

        if "quest_history" not in memory or not isinstance(memory["quest_history"], list):
            memory["quest_history"] = []

        if "npc_relationships" not in memory or not isinstance(memory["npc_relationships"], dict):
            memory["npc_relationships"] = {}

        return memory

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        Clean extracted text.
        """
        return text.strip()
    
    @staticmethod
    def _is_duplicate_text(new_text: str, existing_texts: list[str]) -> bool:
        """
        Simple duplicate check for important events and quest history.
        """
        normalized_new = new_text.lower().strip()

        for text in existing_texts:
            normalized_existing = text.lower().strip()

            if normalized_new == normalized_existing:
                return True

            if normalized_new in normalized_existing or normalized_existing in normalized_new:
                return True

        return False