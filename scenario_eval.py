import json
from typing import Any, Dict, List

from src.memory import MemoryManager
from src.tool_executor import ToolExecutor
from src.tool_planner import ToolPlanner


def load_scenario_cases(
    eval_path: str = "data/scenario_eval_cases.json"
) -> List[Dict[str, Any]]:
    """
    Load multi-turn scenario evaluation cases.
    """
    with open(eval_path, "r", encoding="utf-8") as file:
        return json.load(file)


def check_exact_fields(memory: Dict[str, Any], expected: Dict[str, Any]) -> List[str]:
    """
    Check exact fields in player_profile and quest_state.
    """
    errors = []

    for section in ["player_profile", "quest_state"]:
        expected_section = expected.get(section, {})

        if not isinstance(expected_section, dict):
            continue

        for key, expected_value in expected_section.items():
            actual_value = memory.get(section, {}).get(key, "")

            if str(actual_value).lower() != str(expected_value).lower():
                errors.append(
                    f"{section}.{key}: expected '{expected_value}', got '{actual_value}'"
                )

    return errors


def check_list_contains_keyword_group(
    memory: Dict[str, Any],
    list_name: str,
    keyword_group: List[str]
) -> bool:
    """
    Return True if at least one item in memory[list_name]
    contains all keywords in keyword_group.
    """
    items = memory.get(list_name, [])

    if not isinstance(items, list):
        return False

    normalized_keywords = [keyword.lower() for keyword in keyword_group]

    for item in items:
        item_text = str(item).lower()

        if all(keyword in item_text for keyword in normalized_keywords):
            return True

    return False


def check_list_expectations(
    memory: Dict[str, Any],
    expected: Dict[str, Any]
) -> List[str]:
    """
    Check important_events_contains and quest_history_contains.
    """
    errors = []

    important_events_contains = expected.get("important_events_contains", [])
    if isinstance(important_events_contains, list):
        for keyword_group in important_events_contains:
            if not isinstance(keyword_group, list):
                continue

            if not check_list_contains_keyword_group(
                memory,
                "important_events",
                keyword_group
            ):
                errors.append(
                    f"important_events: no item contains all keywords {keyword_group}. "
                    f"Current: {memory.get('important_events', [])}"
                )

    quest_history_contains = expected.get("quest_history_contains", [])
    if isinstance(quest_history_contains, list):
        for keyword_group in quest_history_contains:
            if not isinstance(keyword_group, list):
                continue

            if not check_list_contains_keyword_group(
                memory,
                "quest_history",
                keyword_group
            ):
                errors.append(
                    f"quest_history: no item contains all keywords {keyword_group}. "
                    f"Current: {memory.get('quest_history', [])}"
                )

    return errors


def run_scenario_steps(
    steps: List[str],
    memory_manager: MemoryManager,
    tool_planner: ToolPlanner,
    tool_executor: ToolExecutor
) -> None:
    """
    Run all player inputs in one scenario without resetting between steps.
    """
    for step_index, player_input in enumerate(steps, start=1):
        print(f"\nStep {step_index}: {player_input}")

        tool_calls = tool_planner.plan(player_input)

        print("Tool calls:")
        print(json.dumps(tool_calls, ensure_ascii=False, indent=2))

        tool_executor.execute_tool_calls(tool_calls)


def evaluate_scenario(
    scenario: Dict[str, Any],
    memory_manager: MemoryManager,
    tool_planner: ToolPlanner,
    tool_executor: ToolExecutor
) -> bool:
    """
    Run one multi-turn scenario and check final memory.
    """
    scenario_name = scenario["scenario_name"]
    steps = scenario["steps"]
    expected = scenario["expected"]

    print(f"\n=== Running scenario: {scenario_name} ===")

    memory_manager.reset_memory()

    run_scenario_steps(
        steps,
        memory_manager,
        tool_planner,
        tool_executor
    )

    final_memory = memory_manager.load_memory()

    print("\nFinal memory:")
    print(json.dumps(final_memory, ensure_ascii=False, indent=2))

    errors = []
    errors.extend(check_exact_fields(final_memory, expected))
    errors.extend(check_list_expectations(final_memory, expected))

    if errors:
        print("Result: FAILED")
        for error in errors:
            print(f"- {error}")
        return False

    print("Result: PASSED")
    return True


def main():
    """
    Run all multi-turn scenario evaluation cases.
    """
    scenarios = load_scenario_cases()

    memory_manager = MemoryManager()
    tool_planner = ToolPlanner()
    tool_executor = ToolExecutor(memory_manager)

    passed_count = 0

    for scenario in scenarios:
        if evaluate_scenario(
            scenario,
            memory_manager,
            tool_planner,
            tool_executor
        ):
            passed_count += 1

    total_count = len(scenarios)

    print("\n=== Scenario Evaluation Summary ===")
    print(f"Passed: {passed_count}/{total_count}")
    print(f"Accuracy: {passed_count / total_count:.2%}")


if __name__ == "__main__":
    main()