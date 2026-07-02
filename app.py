import json

import streamlit as st

from src.agent import NPCAgent
from src.memory import MemoryManager
from src.memory_retriever import MemoryRetriever
from src.tool_executor import ToolExecutor
from src.tool_planner import ToolPlanner
from src.world_embedding_retriever import WorldEmbeddingRetriever


AVAILABLE_NPCS = {
    "luna": "Luna",
    "garrick": "Garrick",
    "elder": "Elder Rowan",
    "nayuta": "Nayuta"
}


def initialize_session_state() -> None:
    """
    Initialize Streamlit session state.
    """
    if "memory_manager" not in st.session_state:
        st.session_state.memory_manager = MemoryManager()

    if "tool_planner" not in st.session_state:
        st.session_state.tool_planner = ToolPlanner()

    if "tool_executor" not in st.session_state:
        st.session_state.tool_executor = ToolExecutor(
            st.session_state.memory_manager
        )

    if "memory_retriever" not in st.session_state:
        st.session_state.memory_retriever = MemoryRetriever()

    if "world_retriever" not in st.session_state:
        st.session_state.world_retriever = WorldEmbeddingRetriever()

    if "current_npc_id" not in st.session_state:
        st.session_state.current_npc_id = "luna"

    if "agent" not in st.session_state:
        st.session_state.agent = NPCAgent(
            npc_id=st.session_state.current_npc_id
        )

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    if "last_tool_calls" not in st.session_state:
        st.session_state.last_tool_calls = []

    if "last_relevant_memories" not in st.session_state:
        st.session_state.last_relevant_memories = []

    if "last_world_knowledge" not in st.session_state:
        st.session_state.last_world_knowledge = []


def switch_npc(npc_id: str) -> None:
    """
    Switch current NPC.
    """
    st.session_state.current_npc_id = npc_id
    st.session_state.agent.switch_npc(npc_id)


def reset_all() -> None:
    """
    Reset memory and UI chat history.
    """
    st.session_state.memory_manager.reset_memory()
    st.session_state.chat_messages = []
    st.session_state.last_tool_calls = []
    st.session_state.last_relevant_memories = []
    st.session_state.last_world_knowledge = []


def process_player_input(player_input: str) -> None:
    """
    Run one full agent turn:
    Tool planning -> tool execution -> memory retrieval -> world retrieval -> NPC response.
    """
    npc_id = st.session_state.current_npc_id
    agent = st.session_state.agent
    memory_manager = st.session_state.memory_manager
    tool_planner = st.session_state.tool_planner
    tool_executor = st.session_state.tool_executor
    memory_retriever = st.session_state.memory_retriever
    world_retriever = st.session_state.world_retriever

    tool_calls = tool_planner.plan(player_input, npc_id)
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

    npc_name = agent.get_current_npc_name()

    memory_manager.add_conversation_memory(
        f"Player said to {npc_name}: {player_input}"
    )
    memory_manager.add_conversation_memory(
        f"{npc_name} replied: {npc_response}"
    )

    st.session_state.chat_messages.append(
        {
            "role": "user",
            "name": "You",
            "content": player_input
        }
    )

    st.session_state.chat_messages.append(
        {
            "role": "assistant",
            "name": npc_name,
            "content": npc_response
        }
    )

    st.session_state.last_tool_calls = tool_calls
    st.session_state.last_relevant_memories = relevant_memories
    st.session_state.last_world_knowledge = world_knowledge


def render_sidebar() -> None:
    """
    Render sidebar controls.
    """
    st.sidebar.title("Game NPC Memory Agent")

    selected_npc = st.sidebar.selectbox(
        "Choose NPC",
        options=list(AVAILABLE_NPCS.keys()),
        format_func=lambda npc_id: AVAILABLE_NPCS[npc_id],
        index=list(AVAILABLE_NPCS.keys()).index(st.session_state.current_npc_id)
    )

    if selected_npc != st.session_state.current_npc_id:
        switch_npc(selected_npc)
        st.sidebar.success(f"Switched to {AVAILABLE_NPCS[selected_npc]}")

    st.sidebar.divider()

    if st.sidebar.button("Reset Memory and Chat"):
        reset_all()
        st.sidebar.success("Memory and chat history reset.")

    st.sidebar.divider()

    memory = st.session_state.memory_manager.load_memory()

    with st.sidebar.expander("Current Memory", expanded=False):
        st.json(memory)

    relationships = memory.get("npc_relationships", {})
    with st.sidebar.expander("NPC Relationships", expanded=False):
        st.json(relationships)


def render_chat() -> None:
    """
    Render chat messages and input box.
    """
    npc_name = st.session_state.agent.get_current_npc_name()

    st.title("Game NPC Memory Agent")
    st.caption(f"Current NPC: {npc_name}")

    for message in st.session_state.chat_messages:
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(f"**{message['name']}**: {message['content']}")
        else:
            with st.chat_message("assistant"):
                st.markdown(f"**{message['name']}**: {message['content']}")

    player_input = st.chat_input(f"Talk to {npc_name}...")

    if player_input:
        process_player_input(player_input)
        st.rerun()


def render_debug_panels() -> None:
    """
    Render debug information.
    """
    st.divider()
    st.subheader("Debug Panel")

    tab_tool_calls, tab_memory, tab_world = st.tabs(
        [
            "Tool Calls",
            "Relevant Memories",
            "World Knowledge"
        ]
    )

    with tab_tool_calls:
        st.json(st.session_state.last_tool_calls)

    with tab_memory:
        st.json(st.session_state.last_relevant_memories)

    with tab_world:
        st.json(st.session_state.last_world_knowledge)


def main() -> None:
    """
    Streamlit app entry point.
    """
    st.set_page_config(
        page_title="Game NPC Memory Agent",
        page_icon="🎮",
        layout="wide"
    )

    initialize_session_state()
    render_sidebar()
    render_chat()
    render_debug_panels()


if __name__ == "__main__":
    main()