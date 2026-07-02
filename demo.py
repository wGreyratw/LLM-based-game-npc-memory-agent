import json
from typing import List

from src.agent import NPCAgent
from src.memory import MemoryManager
from src.memory_retriever import MemoryRetriever
from src.tool_executor import ToolExecutor
from src.tool_planner import ToolPlanner


def run_demo_conversation(
    demo_inputs: List[str],
    memory_manager: MemoryManager,
    tool_planner: ToolPlanner,
    tool_executor: ToolExecutor,
    memory_retriever: MemoryRetriever,
    agent: NPCAgent,
) -> None:
    """
    Run a predefined demo conversation.
    """
    for turn_index, player_input in enumerate(demo_inputs, start=1):
        print(f"\n=== Turn {turn_index} ===")
        print(f"You: {player_input}")

        tool_calls = tool_planner.plan(player_input)

        print("\n[Tool Calls]")
        print(json.dumps(tool_calls, ensure_ascii=False, indent=2))

        tool_executor.execute_tool_calls(tool_calls)

        memory = memory_manager.load_memory()
        relevant_memories = memory_retriever.retrieve(player_input, memory)

        print("\n[Relevant Memories]")
        print(json.dumps(relevant_memories, ensure_ascii=False, indent=2))

        npc_response = agent.generate_response(
            player_input,
            memory,
            relevant_memories,
        )

        print(f"\nLuna: {npc_response}")

        memory_manager.add_conversation_memory(f"Player said: {player_input}")
        memory_manager.add_conversation_memory(f"Luna replied: {npc_response}")


def main():
    """
    Run the full project demo.
    """
    memory_manager = MemoryManager()
    tool_planner = ToolPlanner()
    tool_executor = ToolExecutor(memory_manager)
    memory_retriever = MemoryRetriever()
    agent = NPCAgent()

    demo_inputs = [
        "my name is Wu",
        "I am a warrior and my weapon is a sword.",
        "I lost my sword after fighting a dragon.",
        "I need to find a weapon store in the village.",
        "I found the weapon store and bought a new sword.",
        "Do you remember what happened to my sword?",
    ]

    print("=== Game NPC Memory Agent Demo ===")
    print("Resetting memory...\n")

    memory_manager.reset_memory()

    run_demo_conversation(
        demo_inputs,
        memory_manager,
        tool_planner,
        tool_executor,
        memory_retriever,
        agent,
    )

    final_memory = memory_manager.load_memory()

    print("\n=== Final Memory ===")
    print(json.dumps(final_memory, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()