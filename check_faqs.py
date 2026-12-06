import json
from pathlib import Path

FAQ_FILE = Path("data") / "faqs.json"
REQUIRED = ["id", "category", "question", "alternate_questions", "answer"]


def main():
    # 1. Load the file (this fails with a clear message if the JSON is broken)
    try:
        with open(FAQ_FILE, encoding="utf-8") as file:
            faqs = json.load(file)
    except FileNotFoundError:
        print("ERROR: could not find", FAQ_FILE)
        return
    except json.JSONDecodeError as error:
        print("ERROR: faqs.json is not valid JSON.")
        print("Look near line", error.lineno, "(", error.msg, ")")
        return

    problems = []
    seen_ids = set()

    # 2. Check every record
    for number, faq in enumerate(faqs, start=1):
        for field in REQUIRED:
            if field not in faq:
                problems.append(f"Record {number}: missing '{field}'")

        faq_id = faq.get("id")
        if faq_id in seen_ids:
            problems.append(f"Record {number}: duplicate id {faq_id}")
        seen_ids.add(faq_id)

        if not str(faq.get("question", "")).strip():
            problems.append(f"Record {number}: question is empty")
        if not str(faq.get("answer", "")).strip():
            problems.append(f"Record {number}: answer is empty")
        if not isinstance(faq.get("alternate_questions", []), list):
            problems.append(f"Record {number}: alternate_questions must be a list")

    # 3. Print the summary
    total_variants = sum(1 + len(f.get("alternate_questions", [])) for f in faqs)
    categories = sorted({f.get("category", "?") for f in faqs})

    print("FAQs loaded            :", len(faqs))
    print("Question variants total:", total_variants)
    print("Categories             :", ", ".join(categories))

    if problems:
        print("\nProblems found:")
        for problem in problems:
            print(" -", problem)
    else:
        print("\nAll checks passed. Your dataset is ready!")


main()