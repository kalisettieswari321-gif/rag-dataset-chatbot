"""Ask the chatbot the assignment questions and write test_report.md."""

import time
from pathlib import Path

from src.chatbot import RAGChatbot
from src.config import FALLBACK_MESSAGE, SIMILARITY_THRESHOLD, TOP_K

REPORT_PATH = Path(__file__).resolve().parent / "test_report.md"
ANSWER_LIMIT = 160

# Answerable cases pass only when the top record is in one of these categories
# and the answer is not the fallback sentence.
CASES = [
    {
        "type": "Factual",
        "question": "What courses are offered?",
        "expected": "Courses",
        "categories": ["Courses"],
        "fallback_only": False,
    },
    {
        "type": "Factual",
        "question": "What is the admission process?",
        "expected": "Admissions",
        "categories": ["Admissions"],
        "fallback_only": False,
    },
    {
        "type": "Factual",
        "question": "What is the eligibility for B.Tech?",
        "expected": "Eligibility, Admissions, or Courses",
        "categories": ["Eligibility", "Admissions", "Courses"],
        "fallback_only": False,
    },
    {
        "type": "Factual",
        "question": "Does the college provide hostel facilities?",
        "expected": "Hostel",
        "categories": ["Hostel"],
        "fallback_only": False,
    },
    {
        "type": "Factual",
        "question": "What is the placement support?",
        "expected": "Placements",
        "categories": ["Placements"],
        "fallback_only": False,
    },
    {
        "type": "Factual",
        "question": "Is there a library on campus?",
        "expected": "Library",
        "categories": ["Library"],
        "fallback_only": False,
    },
    {
        "type": "Factual",
        "question": "Does the college offer any scholarships?",
        "expected": "Scholarships",
        "categories": ["Scholarships"],
        "fallback_only": False,
    },
    {
        "type": "Paraphrased",
        "question": "Which academic programs can students study?",
        "expected": "Courses",
        "categories": ["Courses"],
        "fallback_only": False,
    },
    {
        "type": "Paraphrased",
        "question": "Does the institution help students find jobs?",
        "expected": "Placements",
        "categories": ["Placements"],
        "fallback_only": False,
    },
    {
        "type": "Paraphrased",
        "question": "How do I get admitted to the college?",
        "expected": "Admissions or Eligibility",
        "categories": ["Admissions", "Eligibility"],
        "fallback_only": False,
    },
    {
        "type": "Out-of-dataset",
        "question": "What is the weather today?",
        "expected": "Exact fallback message",
        "categories": [],
        "fallback_only": True,
    },
    {
        "type": "Out-of-dataset",
        "question": "Who won the cricket match yesterday?",
        "expected": "Exact fallback message",
        "categories": [],
        "fallback_only": True,
    },
    {
        "type": "Out-of-dataset",
        "question": "What is the hostel fee?",
        "expected": "Exact fallback message",
        "categories": [],
        "fallback_only": True,
    },
    {
        "type": "Out-of-dataset",
        "question": "Can international students apply for admission?",
        "expected": "Exact fallback message",
        "categories": [],
        "fallback_only": True,
    },
    {
        "type": "Out-of-dataset",
        "question": "Are there scholarships for international students?",
        "expected": "Exact fallback message",
        "categories": [],
        "fallback_only": True,
    },
    {
        "type": "Out-of-dataset",
        "question": "How much is the bus fee?",
        "expected": "Exact fallback message",
        "categories": [],
        "fallback_only": True,
    },
    {
        "type": "Out-of-dataset",
        "question": "What is the examination fee?",
        "expected": "Exact fallback message",
        "categories": [],
        "fallback_only": True,
    },
]


def table_cell(value: object, limit: int = ANSWER_LIMIT) -> str:
    """Make one Markdown table cell safe and short."""
    text = str(value).replace("|", "\\|").replace("\n", " ").strip()
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def judge(case: dict, result: dict) -> str:
    """Return PASS or FAIL for one chatbot result."""
    if result["error"]:
        return "FAIL"
    answer = result["answer"]
    if case["fallback_only"]:
        return "PASS" if answer == FALLBACK_MESSAGE else "FAIL"
    if answer == FALLBACK_MESSAGE or not result["sources"]:
        return "FAIL"
    top_category = result["sources"][0]["category"]
    if top_category in case["categories"]:
        return "PASS"
    return "FAIL"


def top_score_cell(result: dict) -> str:
    """Describe the highest-ranked retrieved record."""
    if not result["sources"]:
        return "none"
    top = result["sources"][0]
    return f"{top['score']:.4f} ({top['source_id']}, {top['category']})"


def used_records(result: dict) -> str:
    """List the source ids that were sent to the model."""
    used_ids = [str(source["source_id"]) for source in result["sources"] if source["used"]]
    if not used_ids:
        return "0"
    return ", ".join(used_ids)


def build_report(rows: list[dict]) -> str:
    """Build the Markdown report from finished test rows."""
    passed = sum(1 for row in rows if row["status"] == "PASS")
    lines = [
        "# Test Report",
        "",
        "All college details in this project are fictional. "
        "Greenfield Institute of Technology is a demonstration dataset, "
        "not a real institution.",
        "",
        f"Settings: top-k = {TOP_K}, similarity threshold = {SIMILARITY_THRESHOLD}.",
        "",
        "| # | Type | Question | Expected | Actual Result | "
        "Top score (record id, category) | Records used | Status |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {number} | {kind} | {question} | {expected} | {actual} | "
            "{top_score} | {used} | {status} |".format(
                number=row["number"],
                kind=table_cell(row["type"], 20),
                question=table_cell(row["question"], 80),
                expected=table_cell(row["expected"], 40),
                actual=table_cell(row["actual"]),
                top_score=table_cell(row["top_score"], 40),
                used=table_cell(row["used"], 20),
                status=row["status"],
            )
        )
    lines.extend(["", f"{passed} of {len(rows)} passed", ""])
    return "\n".join(lines)


def main() -> None:
    """Run every case and save test_report.md."""
    chatbot = RAGChatbot()
    rows: list[dict] = []
    for number, case in enumerate(CASES, start=1):
        if number > 1:
            time.sleep(1)
        result = chatbot.ask(case["question"])
        status = judge(case, result)
        row = {
            "number": number,
            "type": case["type"],
            "question": case["question"],
            "expected": case["expected"],
            "actual": result["answer"],
            "top_score": top_score_cell(result),
            "used": used_records(result),
            "status": status,
        }
        rows.append(row)
        print(f"{number}. {status} | {case['question']} | {row['top_score']}")

    report = build_report(rows)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print()
    print(report)


if __name__ == "__main__":
    main()
