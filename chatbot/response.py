"""Response generation: decide whether to answer or to say "I don't know"."""

from chatbot.similarity import find_matches
from chatbot.vectorizer import FAQVectorizer

DEFAULT_THRESHOLD = 0.30

MAX_MESSAGE_LENGTH = 500

EMPTY_REPLY = "Please type a question and I will try to help."


def confidence_label(score):
    """Turn a score into a simple word for the user interface."""
    if score >= 0.70:
        return "High"
    if score >= 0.45:
        return "Medium"
    return "Low"


class FAQChatbot:
    """The complete chatbot brain: question in, reply out."""

    def __init__(self, faq_path=None, threshold=DEFAULT_THRESHOLD):
        self.set_threshold(threshold)
        self.faq_vectorizer = FAQVectorizer(faq_path)
        # Topic names from the FAQ file, in order, without repeats
        self.categories = list(
            dict.fromkeys(
                entry["category"]
                for entry in self.faq_vectorizer.entries
                if entry["category"]
            )
        )

    def set_threshold(self, threshold):
        """Change the minimum score. Must be a number from 0 to 1."""
        valid = (
            isinstance(threshold, (int, float))
            and not isinstance(threshold, bool)
            and 0 <= threshold <= 1
        )
        if not valid:
            raise ValueError("Threshold must be a number between 0 and 1.")
        self.threshold = float(threshold)

    def _result(self, status, answer, score=None, matched_question=None,
                category=None, related=None):
        """Every reply has the same keys, so the interface never breaks."""
        return {
            "status": status,  # "answer", "fallback" or "empty"
            "answer": answer,
            "score": score,
            "matched_question": matched_question,
            "category": category,
            "related": related or [],
        }

    def _fallback_text(self):
        topics = ", ".join(self.categories)
        return (
            "Sorry, I don't have an answer for that yet. "
            f"I can help with questions about: {topics}. "
            "Try rephrasing your question or pick one of the suggestions."
        )

    def get_response(self, message):
        """Return the chatbot's reply for one user message."""
        # 1. Empty or non-text input
        if not isinstance(message, str) or not message.strip():
            return self._result("empty", EMPTY_REPLY)

        message = message.strip()[:MAX_MESSAGE_LENGTH]

        # 2. Find the closest FAQs
        matches = find_matches(self.faq_vectorizer, message, top_k=3)

        # 3. Return the stored answer
        if matches and matches[0]["score"] >= self.threshold:
            best = matches[0]
            return self._result(
                "answer",
                best["answer"],
                score=best["score"],
                matched_question=best["question"],
                category=best["category"],
            )

        # 4. Not good enough: polite fallback, no made-up answer
        best_score = matches[0]["score"] if matches else 0.0
        related = [match["question"] for match in matches[:2]]
        return self._result(
            "fallback", self._fallback_text(), score=best_score, related=related
        )

    def suggested_questions(self, count=4):
        """Sample questions for buttons: the first FAQ of each topic."""
        seen_categories = set()
        suggestions = []
        for entry in self.faq_vectorizer.entries:
            if entry["category"] in seen_categories:
                continue
            seen_categories.add(entry["category"])
            suggestions.append(entry["main_question"])
            if len(suggestions) >= count:
                break
        return suggestions