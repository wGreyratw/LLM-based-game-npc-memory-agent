import json
from typing import Any, Dict, List

from src.memory_retriever import MemoryRetriever


def load_eval_cases(eval_path: str = "data/retrieval_eval_cases.json") -> List[Dict[str, Any]]:
    """
    Load retrieval evaluation cases.
    """
    with open(eval_path, "r", encoding="utf-8") as file:
        return json.load(file)


def contains_all_keywords(text: str, keywords: List[str]) -> bool:
    """
    Check whether a text contains all given keywords.
    """
    normalized_text = text.lower()

    return all(keyword.lower() in normalized_text for keyword in keywords)


def check_expected_keywords(
    retrieved_memories: List[str],
    expected_keywords: List[List[str]]
) -> List[str]:
    """
    Check whether each expected keyword group appears in at least one retrieved memory.
    """
    errors = []

    for keyword_group in expected_keywords:
        matched = any(
            contains_all_keywords(memory, keyword_group)
            for memory in retrieved_memories
        )

        if not matched:
            errors.append(
                f"No retrieved memory contains all keywords: {keyword_group}"
            )

    return errors


def evaluate_case(
    case: Dict[str, Any],
    memory_retriever: MemoryRetriever
) -> bool:
    """
    Run one retrieval evaluation case.
    """
    case_name = case["case_name"]
    query = case["query"]
    memory = case["memory"]
    expected_keywords = case["expected_keywords"]

    print(f"\n=== Running retrieval case: {case_name} ===")
    print(f"Query: {query}")

    retrieved_with_scores = memory_retriever.retrieve_with_scores(query, memory)
    retrieved_memories = [
        item["text"]
        for item in retrieved_with_scores
    ]

    print("Retrieved memories:")
    print(json.dumps(retrieved_with_scores, ensure_ascii=False, indent=2))

    errors = check_expected_keywords(
        retrieved_memories,
        expected_keywords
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
    Run all retrieval evaluation cases.
    """
    eval_cases = load_eval_cases()
    memory_retriever = MemoryRetriever(max_results=5)

    passed_count = 0

    for case in eval_cases:
        if evaluate_case(case, memory_retriever):
            passed_count += 1

    total_count = len(eval_cases)

    print("\n=== Retrieval Evaluation Summary ===")
    print(f"Passed: {passed_count}/{total_count}")
    print(f"Accuracy: {passed_count / total_count:.2%}")


if __name__ == "__main__":
    main()