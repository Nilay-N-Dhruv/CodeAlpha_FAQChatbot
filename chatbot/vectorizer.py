"""TF-IDF vectorizer for the FAQ chatbot.

Steps:
  1. Load faqs.json
  2. Make one row for every question variant (main + alternate questions)
  3. Clean each row with the Stage 4 preprocessing
  4. Fit a TF-IDF vectorizer on those rows
"""

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer

from chatbot.preprocessing import preprocess_to_string

# data/faqs.json, found relative to this file so it works from any folder
DEFAULT_FAQ_PATH = Path(__file__).resolve().parent.parent / "data" / "faqs.json"


def load_faqs(path=None):
    """Read the FAQ file and return a list of FAQ dictionaries."""
    path = Path(path) if path else DEFAULT_FAQ_PATH

    try:
        with open(path, encoding="utf-8") as file:
            faqs = json.load(file)
    except FileNotFoundError:
        raise ValueError(f"FAQ file not found: {path}")
    except json.JSONDecodeError as error:
        raise ValueError(
            f"faqs.json is not valid JSON (line {error.lineno}: {error.msg}). "
            "Run check_faqs.py to find the problem."
        )

    if not isinstance(faqs, list) or not faqs:
        raise ValueError("faqs.json must contain a non-empty list of FAQs.")
    return faqs


def build_entries(faqs):
    """Make one entry per question variant.

    An entry remembers which FAQ it came from, so when a variant matches
    we can return the answer of its FAQ.
    """
    entries = []
    for faq in faqs:
        variants = [faq["question"]] + list(faq.get("alternate_questions", []))
        for variant in variants:
            processed = preprocess_to_string(variant)
            if not processed:
                # Nothing useful left after cleaning, so skip it
                continue
            entries.append(
                {
                    "faq_id": faq["id"],
                    "category": faq.get("category", ""),
                    "main_question": faq["question"],
                    "variant": variant,
                    "answer": faq["answer"],
                    "processed": processed,
                }
            )
    return entries


class FAQVectorizer:
    """Holds the FAQ entries and their TF-IDF numbers."""

    def __init__(self, faq_path=None):
        faqs = load_faqs(faq_path)
        self.entries = build_entries(faqs)

        if not self.entries:
            raise ValueError("No usable questions were found in faqs.json.")

        self.vectorizer = TfidfVectorizer()
        # fit_transform: learn the vocabulary + idf, then convert all rows to numbers
        self.matrix = self.vectorizer.fit_transform(
            [entry["processed"] for entry in self.entries]
        )

    def transform(self, text):
        """Turn a user question into a TF-IDF vector (same vocabulary as the FAQs)."""
        return self.vectorizer.transform([preprocess_to_string(text)])

    @property
    def vocabulary(self):
        """Dictionary of word -> column number."""
        return self.vectorizer.vocabulary_

    @property
    def vocabulary_size(self):
        return len(self.vectorizer.vocabulary_)