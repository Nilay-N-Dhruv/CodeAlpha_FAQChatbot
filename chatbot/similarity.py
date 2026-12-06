"""Cosine similarity: find the FAQs closest to the user's question."""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def find_matches(faq_vectorizer, question, top_k=3):
    """Return the best-matching FAQs for a question.

    Returns a list of dictionaries, best first, one per FAQ, like:
      {"faq_id": 1, "category": "Python", "question": "What is Python?",
       "matched_variant": "What is Python?", "answer": "...", "score": 1.0}

    Returns an empty list if the question is empty, has no words the
    FAQs know, or shares nothing with any FAQ.
    """
    # 1. Empty or non-text input
    if not isinstance(question, str) or not question.strip():
        return []

    # 2. Turn the question into numbers (same vocabulary as the FAQs)
    user_vector = faq_vectorizer.transform(question)

    # nnz = number of non-zero numbers. Zero means none of the user's
    # words appear in any FAQ, so there is nothing to compare.
    if user_vector.nnz == 0:
        return []

    # 3. One score for every FAQ row (an array of numbers from 0 to 1)
    scores = cosine_similarity(user_vector, faq_vectorizer.matrix).flatten()

    # 4. Sort from highest to lowest. kind="stable" keeps file order for ties.
    order = np.argsort(-scores, kind="stable")

    # 5. Keep only the best variant of each FAQ
    matches = []
    seen_faq_ids = set()
    for index in order:
        score = float(scores[index])
        if score <= 0:
            break  # all remaining scores are zero
        entry = faq_vectorizer.entries[index]
        if entry["faq_id"] in seen_faq_ids:
            continue
        seen_faq_ids.add(entry["faq_id"])
        matches.append(
            {
                "faq_id": entry["faq_id"],
                "category": entry["category"],
                "question": entry["main_question"],
                "matched_variant": entry["variant"],
                "answer": entry["answer"],
                "score": score,
            }
        )
        if len(matches) >= top_k:
            break

    return matches


def find_best_match(faq_vectorizer, question):
    """Return only the single best match, or None if nothing matches."""
    matches = find_matches(faq_vectorizer, question, top_k=1)
    return matches[0] if matches else None