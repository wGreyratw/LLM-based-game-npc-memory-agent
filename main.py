import json

from src.memory_retriever import MemoryRetriever
from src.agent import NPCAgent
from src.memory import MemoryManager
from src.tool_executor import ToolExecutor
from src.tool_planner import ToolPlanner
from src.world_embedding_retriever import WorldEmbeddingRetriever


def main():
    memory_manager = MemoryManager()
    tool_planner = ToolPlanner()
    tool_executor = ToolExecutor(memory_manager)
    memory_retriever = MemoryRetriever()
    world_retriever = WorldEmbeddingRetriever()
    agent = NPCAgent(npc_id="luna")

    print("=== Game NPC Memory Agent ===")
    print("Type 'exit' to quit.")
    print("Type '/reset' to reset memory.")
    print("Type '/memory' to view memory.")
    print("Type '/debug <query>' to debug memory retrieval.")
    print("Type '/npc <npc_id>' to switch NPC. Available: luna, garrick, elder, nayuta.")
    print("Type '/relationship' to view NPC relationships.")

    while True:
        current_npc_name = agent.get_current_npc_name()
        player_input = input(f"You -> {current_npc_name}: ")

        if player_input.lower() == "exit":
            print("System: Goodbye.")
            break

        if player_input.lower() == "/reset":
            memory_manager.reset_memory()
            print("System: Memory has been reset.")
            continue

        if player_input.lower() == "/memory":
            memory = memory_manager.load_memory()
            print("\n=== Current Memory ===")
            print(json.dumps(memory, ensure_ascii=False, indent=2))
            print("======================\n")
            continue

        if player_input.lower() == "/relationship":
            memory = memory_manager.load_memory()
            relationships = memory.get("npc_relationships", {})
            print("\n=== NPC Relationships ===")
            print(json.dumps(relationships, ensure_ascii=False, indent=2))
            print("=========================\n")
            continue

        if player_input.lower().startswith("/debug "):
            query = player_input[len("/debug "):]
            memory = memory_manager.load_memory()
            relevant_memories = memory_retriever.retrieve_with_scores(query, memory)

            print("\n=== Relevant Memories ===")
            print(json.dumps(relevant_memories, ensure_ascii=False, indent=2))
            print("=========================\n")
            continue

        if player_input.lower().startswith("/world "):
            query = player_input[len("/world "):]
            world_knowledge = world_retriever.retrieve_with_scores(query)

            print("\n=== World Knowledge ===")
            print(json.dumps(world_knowledge, ensure_ascii=False, indent=2))
            print("=======================\n")
            continue

        if player_input.lower().startswith("/npc "):
            npc_id = player_input[len("/npc "):].strip().lower()

            try:
                agent.switch_npc(npc_id)
                print(f"System: Switched to NPC: {agent.get_current_npc_name()}")
            except FileNotFoundError:
                print(f"System: NPC '{npc_id}' not found. Available: luna, garrick, elder, nayuta.")

            continue

        tool_calls = tool_planner.plan(player_input, agent.npc_id)
        tool_executor.execute_tool_calls(tool_calls)

        memory = memory_manager.load_memory()
        relevant_memories = memory_retriever.retrieve(player_input, memory)
        world_knowledge = world_retriever.retrieve(player_input)

        npc_response = agent.generate_response(
            player_input,
            memory,
            relevant_memories,
            world_knowledge
        )

        print(f"{agent.get_current_npc_name()}: {npc_response}")

        memory_manager.add_conversation_memory(f"Player said to {agent.get_current_npc_name()}: {player_input}")
        memory_manager.add_conversation_memory(f"{agent.get_current_npc_name()} replied: {npc_response}")


if __name__ == "__main__":
    main()