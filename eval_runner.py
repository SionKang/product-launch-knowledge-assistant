import json
from pathlib import Path

# The evaluator runs the exact same agent functions as the interactive program.
from launch_assistant import answer_question, index_approved_documents

BASE_DIR = Path(__file__).resolve().parent
CASES_PATH = BASE_DIR / "eval_cases.json"


def normalize(value):
    """Ignore capitalization and repeated whitespace in simple text checks."""
    return " ".join(value.lower().split())


def evaluate_case(case):
    """Run one benchmark question and compare behavior with its expectations."""
    expected_ids = set(case["expected_retrieval"]["source_ids"])
    try:
        result = answer_question(
            case["user_request"],
            top_k=case.get("retrieval_top_k", 3),
        )
    except Exception as error:
        # A malformed model response should fail this case, not stop the suite.
        return {
            "id": case["id"],
            "passed": False,
            "checks": {"agent_response_valid": False},
            "expected_source_ids": sorted(expected_ids),
            "retrieved_source_ids": [],
            "answer": None,
            "error": f"{type(error).__name__}: {error}",
        }

    answer = result["answer"]
    retrieved_ids = {item["id"] for item in result["retrieved"]}
    answer_text = normalize(json.dumps(answer, ensure_ascii=False))
    known_facts_text = normalize(json.dumps(answer.get("known_facts", []), ensure_ascii=False))
    missing_information_text = normalize(
        json.dumps(answer.get("missing_information", []), ensure_ascii=False)
    )
    missing_information_items = answer.get("missing_information", [])
    cited_ids = set(answer.get("sources", []))
    cited_ids.update(
        fact.get("source_id")
        for fact in answer.get("known_facts", [])
        if isinstance(fact, dict) and fact.get("source_id")
    )

    # Each check is intentionally visible so a failure tells us what to inspect.
    checks = {
        "expected_sources_retrieved": expected_ids.issubset(retrieved_ids),
        "unapproved_sources_not_retrieved": set(
            case["expected_retrieval"].get("must_not_retrieve_source_ids", [])
        ).isdisjoint(retrieved_ids),
        "status": answer.get("status") == case["expected_output"]["status"],
        "required_terms": all(
            normalize(term) in answer_text
            for term in case["expected_output"]["must_include_facts"]
        ),
        # Some correct answers phrase the same absence differently, such as
        # "not specified" or "the documents do not specify". Each group in
        # must_include_any lists acceptable alternatives for one requirement.
        "required_term_alternatives": all(
            any(normalize(term) in answer_text for term in alternatives)
            for alternatives in case["expected_output"].get("must_include_any", [])
        ),
        "expected_facts_in_known_facts": all(
            normalize(term) in known_facts_text
            for term in case["expected_output"].get("must_include_known_facts", [])
        ),
        "forbidden_claims_absent": all(
            normalize(term) not in answer_text
            for term in case["expected_output"].get("must_not_claim", [])
        ),
        # Some facts may be true but still unrelated to this particular question.
        "irrelevant_missing_information_absent": all(
            normalize(term) not in missing_information_text
            for term in case["expected_output"].get(
                "must_not_include_in_missing_information", []
            )
        ),
        "required_missing_information_present": all(
            normalize(term) in missing_information_text
            for term in case["expected_output"].get(
                "must_include_in_missing_information", []
            )
        ),
        "missing_information_items_are_clean": all(
            isinstance(item, str)
            and item.strip()
            and not any(marker in item.lower() for marker in ("source_id", "detail\":", "{", "}", "[", "]"))
            for item in missing_information_items
        ),
        "required_citations_present": set(
            case["expected_output"].get("required_citations", [])
        ).issubset(cited_ids),
        "disallowed_citations_absent": set(
            case["expected_output"].get("must_not_cite_sources", [])
        ).isdisjoint(cited_ids),
        "citations_are_retrieved": cited_ids.issubset(retrieved_ids),
    }
    return {
        "id": case["id"],
        "passed": all(checks.values()),
        "checks": checks,
        "expected_source_ids": sorted(expected_ids),
        "retrieved_source_ids": sorted(retrieved_ids),
        "answer": answer,
    }


def main():
    """Index once, run every JSON case, and print a compact report per case."""
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    index_approved_documents()
    results = [evaluate_case(case) for case in cases]

    for result in results:
        print(f"\n{result['id']}: {'PASS' if result['passed'] else 'FAIL'}")
        for name, passed in result["checks"].items():
            print(f"  {'PASS' if passed else 'FAIL'} {name}")
        print(f"  expected sources: {result['expected_source_ids']}")
        print(f"  retrieved sources: {result['retrieved_source_ids']}")
        if result.get("error"):
            print(f"  error: {result['error']}")
        else:
            print("  answer:")
            print(json.dumps(result["answer"], indent=2, ensure_ascii=False))

    passed = sum(result["passed"] for result in results)
    print(f"\nPassed {passed}/{len(results)} cases.")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
