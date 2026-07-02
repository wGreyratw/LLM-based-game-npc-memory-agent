# Game NPC Memory Agent

An LLM-based game NPC memory agent with tool calling, structured long-term memory, multi-NPC support, relationship tracking, world knowledge retrieval, and a Streamlit UI.

This project explores how game NPCs can remember player information, track quest progress, retrieve relevant memories, and generate responses grounded in both player history and predefined world knowledge.

## Features

- LLM-powered NPC dialogue using DeepSeek API
- Multi-NPC persona configuration
- Shared player memory across NPCs
- Structured long-term memory
- Tool-calling-style memory update
- Player profile tracking
- Important event memory
- Quest state and quest history tracking
- NPC relationship / trust system
- Keyword-based player memory retrieval
- Embedding-based world knowledge retrieval
- RAG-style NPC response generation
- Command-line interaction
- Streamlit web UI
- Evaluation scripts for memory update, retrieval, scenario consistency, and world knowledge retrieval

## Project Structure

```text
game-npc-memory-agent/
├── data/
│   ├── memory.json
│   ├── npc_profile.json
│   ├── eval_cases.json
│   ├── retrieval_eval_cases.json
│   ├── scenario_eval_cases.json
│   ├── world_retrieval_eval_cases.json
│   ├── npcs/
│   │   ├── luna.json
│   │   ├── garrick.json
│   │   ├── elder.json
│   │   └── nayuta.json
│   └── world_knowledge/
│       ├── village.md
│       ├── blacksmith.md
│       ├── forest.md
│       ├── dragon.md
│       ├── herbs.md
│       └── nayuta.md
├── src/
│   ├── agent.py
│   ├── memory.py
│   ├── memory_retriever.py
│   ├── tool_planner.py
│   ├── tool_executor.py
│   ├── world_retriever.py
│   └── world_embedding_retriever.py
├── app.py
├── main.py
├── demo.py
├── eval.py
├── retrieval_eval.py
├── scenario_eval.py
├── world_retrieval_eval.py
├── requirements.txt
├── README.md
├── .gitignore
└── .streamlit/
    └── config.toml
```

## Core Workflow
The system follows this workflow:

```text
Player input
↓
ToolPlanner uses the LLM to decide which memory tools should be called
↓
ToolExecutor executes the tool calls
↓
MemoryManager updates structured memory
↓
MemoryRetriever retrieves relevant player memories
↓
WorldEmbeddingRetriever retrieves relevant world knowledge
↓
NPCAgent generates an NPC response based on:
  - NPC persona
  - player memory
  - relevant memories
  - quest state
  - NPC relationship
  - world knowledge
↓
Conversation history is saved
```

## Memory Schema

The player memory is stored in `data/memory.json`.

```json
{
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
```

The memory system tracks:

* player profile
* conversation history
* important events
* current quest state
* completed quest history
* NPC relationship states

## NPCs

The project supports multiple NPCs. Each NPC has its own persona configuration under `data/npcs/`.

Current NPCs:

* Luna: village herbalist
* Garrick: village blacksmith
* Elder Rowan: village elder
* Nayuta: the player's younger sister

Different NPCs share the same player memory but generate responses based on their own persona and relationship with the player.

## Available Memory Tools

The ToolPlanner can generate the following tool calls:

```text
update_player_profile
add_important_event
update_quest_state
add_quest_history
update_npc_relationship
```

The ToolExecutor receives these tool calls and executes the corresponding Python functions in `MemoryManager`.

## World Knowledge Retrieval

The project includes predefined world knowledge under `data/world_knowledge/`.

The world knowledge files describe:

* Alderbrook Village
* Garrick's forge
* the old forest
* the dragon
* healing herbs
* Nayuta's personality

The project first implemented keyword-based world retrieval, then upgraded it to embedding-based retrieval using `sentence-transformers`.

World knowledge is retrieved and injected into the NPC prompt to reduce hallucination and make NPC responses more consistent with the game setting.

## How to Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Create `.env`

Create a `.env` file in the project root:

```text
DEEPSEEK_API_KEY=your_api_key
```

Do not upload `.env` to GitHub.

### 3. Run command-line mode

```bash
python main.py
```

Available commands:

```text
/reset           Reset memory
/memory          Show current memory
/relationship    Show NPC relationships
/debug <query>   Debug player memory retrieval
/world <query>   Debug world knowledge retrieval
/npc <npc_id>    Switch NPC
exit             Quit
```

Example NPC switch:

```text
/npc luna
/npc garrick
/npc elder
/npc nayuta
```

### 4. Run Streamlit UI

```bash
streamlit run app.py --server.fileWatcherType none
```

The Streamlit UI supports:

* NPC selection
* chat interaction
* memory display
* NPC relationship display
* tool call debugging
* relevant memory display
* world knowledge display

### 5. Run demo

```bash
python demo.py
```

The demo runs a scripted multi-turn conversation and prints:

* tool calls
* relevant memories
* NPC responses
* final memory

## Evaluation

This project includes four evaluation scripts.

### Memory Update Evaluation

```bash
python eval.py
```

Tests whether ToolPlanner and ToolExecutor correctly update structured memory.

Current result:

```text
Passed: 5/5
Accuracy: 100.00%
```

### Player Memory Retrieval Evaluation

```bash
python retrieval_eval.py
```

Tests whether MemoryRetriever can retrieve relevant player memories.

Current result:

```text
Passed: 3/3
Accuracy: 100.00%
```

### Multi-turn Scenario Evaluation

```bash
python scenario_eval.py
```

Tests whether memory can be updated correctly across multi-turn scenarios.

Current result:

```text
Passed: 3/3
Accuracy: 100.00%
```

### World Knowledge Retrieval Evaluation

```bash
python world_retrieval_eval.py
```

Tests whether WorldEmbeddingRetriever can retrieve relevant world knowledge.

Current result:

```text
Passed: 5/5
Accuracy: 100.00%
```

These results only indicate performance on the predefined basic test cases. They do not imply that the system is perfect in all scenarios.

## Example Use Case

A player tells Luna:

```text
my name is Wu
I lost my sword after fighting a dragon.
```

The system updates player memory:

```json
{
  "player_profile": {
    "name": "Wu",
    "weapon_status": "lost"
  },
  "important_events": [
    "Lost sword after fighting a dragon."
  ]
}
```

The player then switches to Garrick:

```text
/npc garrick
Where can I fix my blade?
```

The system retrieves:

* player memory about the lost sword
* world knowledge about Garrick's forge and weapon repair

Then Garrick responds based on his blacksmith persona and the retrieved context.

## Tech Stack

* Python
* DeepSeek API
* OpenAI-compatible SDK
* Streamlit
* sentence-transformers
* NumPy
* JSON-based memory storage
* dotenv

## Version Notes

### Version 1.0

Demo-ready NPC memory agent with tool-based memory update, structured memory, retrieval, evaluation, and demo script.

### Version 1.1

Added multi-NPC support with separate NPC persona files.

### Version 1.2

Added NPC relationship and trust system.

### Version 1.3

Added world knowledge retrieval.

### Version 1.3.2

Upgraded world knowledge retrieval to embedding-based semantic retrieval.

### Version 1.3.3

Added world retrieval evaluation.

### Version 1.4

Added Streamlit web UI.

## Limitations

* The memory update process depends on LLM-generated tool calls, so occasional mistakes may still occur.
* The evaluation cases are small and mainly cover basic scenarios.
* The world knowledge base is manually written and limited in size.
* The project currently uses JSON storage instead of a database.
* The Streamlit UI is a prototype interface, not a production-ready application.

## Future Improvements

* Add more evaluation cases
* Add persistent database storage
* Improve tool call validation
* Add more complex quest transitions
* Support independent conversation histories for different NPCs
* Expand the world knowledge base
* Add deployment support for online demo sharing







