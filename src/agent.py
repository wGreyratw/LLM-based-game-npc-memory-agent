import json
import os
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI


class NPCAgent:
    """
    An LLM-powered NPC agent that responds based on NPC profile and memory.
    This version supports multiple NPC profiles.
    """

    def __init__(self, npc_id: str = "luna", npc_dir: str = "data/npcs"):
        load_dotenv()

        self.npc_dir = Path(npc_dir)
        self.npc_id = npc_id
        self.profile = self.load_profile(npc_id)

        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is not set. Please check your .env file.")

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )

    def load_profile(self, npc_id: str) -> Dict[str, Any]:
        """
        Load NPC profile by npc_id.
        Example: npc_id='luna' -> data/npcs/luna.json
        """
        profile_path = self.npc_dir / f"{npc_id}.json"

        if not profile_path.exists():
            raise FileNotFoundError(f"NPC profile not found: {profile_path}")

        with open(profile_path, "r", encoding="utf-8") as file:
            return json.load(file)

    def switch_npc(self, npc_id: str) -> None:
        """
        Switch current NPC by loading another NPC profile.
        """
        self.profile = self.load_profile(npc_id)
        self.npc_id = npc_id

    def get_current_npc_name(self) -> str:
        """
        Return current NPC display name.
        """
        return self.profile.get("npc_name", "NPC")

    def build_system_prompt(
        self,
        memory: Dict[str, Any],
        relevant_memories: List[str] | None = None,
        world_knowledge: List[str] | None = None
    ) -> str:
        """
        Build the system prompt using NPC profile, memory, and retrieved relevant memories.
        """
        npc_name = self.profile.get("npc_name", "NPC")
        npc_id = self.profile.get("npc_id", self.npc_id)
        role = self.profile.get("role", "villager")
        personality = self.profile.get("personality", [])
        background = self.profile.get("background", "")
        speaking_style = self.profile.get("speaking_style", "")
        rules = self.profile.get("rules", [])

        player_profile = memory.get("player_profile", {})
        conversation_memory = memory.get("conversation_memory", [])
        important_events = memory.get("important_events", [])
        quest_state = memory.get("quest_state", {})
        quest_history = memory.get("quest_history", [])
        npc_relationships = memory.get("npc_relationships", {})
        current_relationship = npc_relationships.get(npc_id, {
            "trust": 0,
            "attitude": "neutral"
        })

        recent_memory = conversation_memory[-5:]
        recent_events = important_events[-5:]
        recent_quest_history = quest_history[-5:]

        if relevant_memories is None:
            relevant_memories = []

        if world_knowledge is None:
            world_knowledge = []

        prompt = f"""
You are {npc_name}, a {role} in a fantasy game.

Current NPC:
- NPC ID: {npc_id}
- Name: {npc_name}
- Role: {role}
- Personality: {", ".join(personality)}
- Background: {background}
- Speaking style: {speaking_style}

Rules:
{self._format_list(rules)}

Player Profile:
{json.dumps(player_profile, ensure_ascii=False, indent=2)}

Relationship With Player:
{json.dumps(current_relationship, ensure_ascii=False, indent=2)}

Recent Memory:
{self._format_list(recent_memory)}

Important Events:
{self._format_list(recent_events)}

Relevant Memories:
{self._format_list(relevant_memories)}

World Knowledge:
{self._format_list(world_knowledge)}

Quest State:
{json.dumps(quest_state, ensure_ascii=False, indent=2)}

Quest History:
{self._format_list(recent_quest_history)}

You must stay in character as {npc_name}.
Do not say you are an AI model.
Use the memory when it is relevant.
If relevant memories are provided, use them as the main evidence for your answer.
If multiple relevant memories describe a sequence of events, summarize the full sequence in order.
Do not ignore important later events in the relevant memories.
When using relevant memories, do not change the factual details.
Keep your response natural and concise.
When using memory, do not invent names, locations, or factual details that are not present in the memory, quest state, quest history, or NPC background.
Adjust your tone based on your relationship with the player.
If trust is high, sound warmer or more protective.
If trust is low, sound colder or more cautious.
Use world knowledge when answering questions about locations, NPCs, places, history, monsters, herbs, weapons, or village facts.
Do not invent extra details about where items grow, who owns places, or how things work unless they are explicitly stated in world knowledge.
Do not assume the player's current physical location unless it is stated in memory or player input.
Do not invent names, locations, or world facts that are not present in the NPC background, memory, or world knowledge.
If world knowledge conflicts with memory, treat memory as the player's personal experience and world knowledge as general setting information.
"""
        return prompt.strip()

    def generate_response(
        self,
        player_input: str,
        memory: Dict[str, Any],
        relevant_memories: List[str] | None = None,
        world_knowledge: List[str] | None = None
    ) -> str:
        """
        Generate NPC response using DeepSeek.
        """
        system_prompt = self.build_system_prompt(
            memory,
            relevant_memories,
            world_knowledge
        )

        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": player_input
                }
            ],
            temperature=0.8,
        )

        content = response.choices[0].message.content

        if content is None:
            return "I'm sorry, I could not generate a response."

        return content

    @staticmethod
    def _format_list(items: List[str]) -> str:
        """
        Format a list into bullet points.
        """
        if not items:
            return "- None"

        return "\n".join([f"- {item}" for item in items])