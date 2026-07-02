import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI


class ToolPlanner:
    """
    Use DeepSeek to decide which memory tools should be called
    based on the player's input.
    """

    def __init__(self):
        load_dotenv()

        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            raise ValueError("DEEPSEEK_API_KEY is not set. Please check your .env file.")

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com"
        )

    def plan(self, player_input: str, npc_id: str = "") -> List[Dict[str, Any]]:
        """
        Return a list of tool calls.
        """
        system_prompt = """
You are a tool planning module for a game NPC memory agent.

Your task is to decide which memory tools should be called based on the player's message.

Return ONLY valid JSON. Do not include markdown. Do not include explanations.

The JSON format must be exactly:
{
  "tool_calls": [
    {
      "tool_name": "",
      "arguments": {}
    }
  ]
}

Available tools:

1. update_player_profile
Arguments:
{
  "key": "name | role | weapon | weapon_status",
  "value": "string"
}

Use this tool when the player explicitly provides stable profile information.
Use weapon_status to track the current condition of the player's weapon, such as lost, broken, repaired, or new.

2. add_important_event
Arguments:
{
  "event": "string"
}

Use this tool when the player mentions an important event that the NPC should remember.

3. update_quest_state
Arguments:
{
  "key": "current_goal | status | related_location | related_npc",
  "value": "string"
}

Use this tool when the player mentions a current goal, quest progress, related location, or related NPC.

4. add_quest_history
Arguments:
{
  "quest": "string"
}

Use this tool when the player says a quest or goal has been completed, resolved, achieved, found, bought, repaired, delivered, defeated, or finished.

If the player's message completes the current goal, you MUST call both:
- update_quest_state with key="status" and value="completed"
- add_quest_history with a complete short quest summary

5. update_npc_relationship
Arguments:
{
  "npc_id": "string",
  "trust_delta": "integer",
  "attitude": "neutral | friendly | protective | annoyed | grateful | clingy | respectful"
}

Use this tool when the player's message should change the current NPC's relationship with the player.

Rules:
- If no tool is needed, return {"tool_calls": []}.
- Do not invent information.
- Keep values concise.
- Use complete short sentences for important events and quest history.
- For quest status, use one of "not_started", "active", "completed", or "".
- If the player says they need to do something, set quest_state.status to "active".
- If the player says they found, bought, repaired, defeated, completed, or finished something related to the current goal, set quest_state.status to "completed".
- If the player completes a goal, always call add_quest_history.
- Do not put completed quests only into important_events.
- If the player says they found the place they were looking for, set quest_state.status to "completed".
- If the player says "I found the weapon store and bought a new sword", you MUST call update_quest_state with key="status" and value="completed".
- If the player says they found a target location and achieved the goal there, the quest is completed.
- If the player says they bought, repaired, recovered, delivered, defeated, or obtained the target object related to the current goal, set quest_state.status to "completed".
- When a quest is completed, always call update_quest_state with key="status" and value="completed", even if the previous status was active.
- important_events are for general memorable facts.
- quest_history is specifically for completed goals or resolved quests.
- If the player buys, obtains, receives, repairs, or replaces a weapon, call update_player_profile with key="weapon_status".
- If the player buys a new weapon, set weapon_status to "new".
- If the player repairs a weapon, set weapon_status to "repaired".
- If the player loses a weapon, set weapon_status to "lost".
- If the player breaks a weapon, set weapon_status to "broken".
- If the player says "my name is X", call update_player_profile with key="name" and value="X".
- If the player says "I am a warrior/knight/mage/etc.", call update_player_profile with key="role".
- If the player says "my weapon is X", call update_player_profile with key="weapon".
- If the player says a weapon was lost, broken, repaired, replaced, or newly bought, always update weapon_status.
- If the player says they lost something important, add it to important_events.
- If the player says they found or recovered something they previously lost, add it to quest_history.
- If the player says they repaired a broken weapon, set weapon_status to "repaired" and add the repair result to quest_history.
- If the player says they bought a new sword or new weapon, set weapon_status to "new" and add the purchase result to quest_history.

Examples:
- Player message: "I found the weapon store and bought a new sword."
  Tool calls:
  1. update_player_profile key="weapon_status", value="new"
  2. update_quest_state key="status", value="completed"
  3. add_quest_history quest="The player found the weapon store and bought a new sword."

Relationship rules:
- For update_npc_relationship, use the Current NPC ID as npc_id.
- If the player is kind, loyal, helpful, respectful, or protective, increase trust.
- If the player insults, threatens, betrays, or abandons the NPC, decrease trust.
- If the player promises to stay with Nayuta or gives her attention, increase Nayuta's trust and use attitude "clingy" or "protective".
- If the player asks Garrick for weapon help or respects his craft, increase Garrick's trust and use attitude "respectful".
- If the player follows Elder Rowan's guidance or completes quests, increase Elder Rowan's trust and use attitude "friendly".
- trust_delta should usually be between -10 and 10.
- Do not update relationship for every message. Only update it when the player's message clearly affects the relationship.
"""

        response = self.client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt.strip()
                },
                {
                    "role": "user",
                    "content": f"Current NPC ID: {npc_id}\nPlayer message: {player_input}"
                }
            ],
            temperature=0,
        )

        content = response.choices[0].message.content

        if content is None:
            return []

        return self._parse_tool_calls(content)

    def _parse_tool_calls(self, content: str) -> List[Dict[str, Any]]:
        """
        Parse model output as tool calls.
        """
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return []

        tool_calls = data.get("tool_calls", [])

        if not isinstance(tool_calls, list):
            return []

        valid_tool_calls = []

        for tool_call in tool_calls:
            if not isinstance(tool_call, dict):
                continue

            tool_name = tool_call.get("tool_name", "")
            arguments = tool_call.get("arguments", {})

            if not isinstance(tool_name, str):
                continue

            if not isinstance(arguments, dict):
                continue

            valid_tool_calls.append(
                {
                    "tool_name": tool_name,
                    "arguments": arguments
                }
            )

        return valid_tool_calls