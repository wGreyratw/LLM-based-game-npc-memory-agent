import json
from pathlib import Path
from typing import Any, Dict, List

from src.memory import MemoryManager
from src.tool_executor import ToolExecutor
from src.tool_planner import ToolPlanner


def load_eval_cases(eval_path: str = "data/eval_cases.json") -> List[Dict[str, Any]]:
    """
    Load evaluation cases from a JSON file.
    """
    with open(eval_path, "r", encoding="utf-8") as file:
        return json.load(file)


def check_exact_fields(memory: Dict[str, Any], expected: Dict[str, Any]) -> List[str]:
    """
    Check exact key-value fields in player_profile and quest_state.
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


def check_list_contains(
    memory: Dict[str, Any],
    list_name: str,
    keywords: List[str],
) -> List[str]:
    """
    Check whether at least one item in a memory list contains all given keywords.
    """
    errors = []
    items = memory.get(list_name, [])

    if not isinstance(items, list):
        return [f"{list_name} is not a list"]

    normalized_items = [str(item).lower() for item in items]
    normalized_keywords = [keyword.lower() for keyword in keywords]

    matched = any(
        all(keyword in item for keyword in normalized_keywords)
        for item in normalized_items
    )

    if not matched:
        errors.append(
            f"{list_name}: no item contains all keywords {keywords}. Current items: {items}"
        )

    return errors


def check_field_contains(
    memory: Dict[str, Any],
    section: str,
    field: str,
    keywords: List[str],
) -> List[str]:
    """
    Check whether a specific text field contains all given keywords.
    """
    value = memory.get(section, {}).get(field, "")
    normalized_value = str(value).lower()

    missing_keywords = [
        keyword for keyword in keywords
        if keyword.lower() not in normalized_value
    ]

    if missing_keywords:
        return [
            f"{section}.{field}: missing keywords {missing_keywords}. Current value: '{value}'"
        ]

    return []


def evaluate_case(
    case: Dict[str, Any],
    memory_manager: MemoryManager,
    tool_planner: ToolPlanner,
    tool_executor: ToolExecutor,
) -> bool:
    """
    Run one evaluation case.
    """
    case_name = case["case_name"]
    player_input = case["input"]
    expected = case["expected"]

    print(f"\n=== Running case: {case_name} ===")
    print(f"Input: {player_input}")

    memory_manager.reset_memory()

    tool_calls = tool_planner.plan(player_input)
    print("Tool calls:")
    print(json.dumps(tool_calls, ensure_ascii=False, indent=2))

    tool_executor.execute_tool_calls(tool_calls)

    memory = memory_manager.load_memory()
    print("Memory after execution:")
    print(json.dumps(memory, ensure_ascii=False, indent=2))

    errors = []

    errors.extend(check_exact_fields(memory, expected))

    important_event_keywords = expected.get("important_events_contains", [])
    if important_event_keywords:
        errors.extend(
            check_list_contains(
                memory,
                "important_events",
                important_event_keywords,
            )
        )

    quest_history_keywords = expected.get("quest_history_contains", [])
    if quest_history_keywords:
        errors.extend(
            check_list_contains(
                memory,
                "quest_history",
                quest_history_keywords,
            )
        )

    quest_state_contains = expected.get("quest_state_contains", {})
    if isinstance(quest_state_contains, dict):
        for field, keywords in quest_state_contains.items():
            if isinstance(keywords, list):
                errors.extend(
                    check_field_contains(
                        memory,
                        "quest_state",
                        field,
                        keywords,
                    )
                )

    if errors:
        print("Result: FAILED")
        for error in errors:
            print(f"- {error}")
        return False

    print("Result: PASSED")
    return True


def main():
    """
    Run all evaluation cases.
    """
    eval_cases = load_eval_cases()

    memory_manager = MemoryManager()
    tool_planner = ToolPlanner()
    tool_executor = ToolExecutor(memory_manager)

    passed_count = 0

    for case in eval_cases:
        if evaluate_case(case, memory_manager, tool_planner, tool_executor):
            passed_count += 1

    total_count = len(eval_cases)

    print("\n=== Evaluation Summary ===")
    print(f"Passed: {passed_count}/{total_count}")
    print(f"Accuracy: {passed_count / total_count:.2%}")


if __name__ == "__main__":
    main()