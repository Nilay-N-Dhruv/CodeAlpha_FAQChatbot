"""Automated tests for the FAQ chatbot (Stages 4 to 7)."""

import pytest

from chatbot.preprocessing import clean_text, preprocess
from chatbot.response import FAQChatbot
from chatbot.similarity import find_matches
from chatbot.vectorizer import FAQVectorizer, load_faqs


# Building the model takes a moment, so we build it once and share it.
@pytest.fixture(scope="module")
def bot():
    return FAQChatbot()


@pytest.fixture(scope="module")
def vectorizer(bot):
    return bot.faq_vectorizer


# ---------- STAGE 4: PREPROCESSING ----------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("What is Python?", "what is python"),
        ("  Hello,   WORLD!!  ", "hello world"),
        ("python's lists", "python lists"),
        ("don't", "dont"),
        ("", ""),
        (None, ""),
        (123, ""),
    ],
)
def test_clean_text(text, expected):
    assert clean_text(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ("What is Python?", ["python"]),
        ("Can you tell me how to LEARN Python???", ["learn", "python"]),
        ("What are the Python Dictionaries?", ["python", "dictionary"]),
        ("What is it?", []),
        ("???", []),
        ("", []),
    ],
)
def test_preprocess(text, expected):
    assert preprocess(text) == expected


# ---------- STAGES 3 AND 5: DATASET AND TF-IDF ----------

def test_faq_file_is_valid():
    faqs = load_faqs()
    assert len(faqs) >= 40
    ids = [faq["id"] for faq in faqs]
    assert len(ids) == len(set(ids)), "Two FAQs share the same id"
    for faq in faqs:
        assert faq["question"].strip()
        assert faq["answer"].strip()


def test_matrix_shape_matches_entries(vectorizer):
    rows, columns = vectorizer.matrix.shape
    assert rows == len(vectorizer.entries)
    assert columns == vectorizer.vocabulary_size
    assert rows >= 40


def test_bad_faq_file_gives_clear_error(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("[ this is not json ", encoding="utf-8")
    with pytest.raises(ValueError):
        FAQVectorizer(broken)
    with pytest.raises(ValueError):
        FAQVectorizer(tmp_path / "missing.json")


# ---------- STAGE 6: COSINE SIMILARITY ----------

@pytest.mark.parametrize(
    "question",
    ["", "   ", None, "???", "hello", "tell me about cricket"],
)
def test_no_match_for_empty_or_unknown(vectorizer, question):
    assert find_matches(vectorizer, question) == []


@pytest.mark.parametrize(
    "question, expected_id",
    [
        ("What is Python?", 1),
        ("how to learn python", 2),
        ("explain tokenization", 32),
        ("what is machine learning", 16),
        ("what is a neural network", 19),
        ("define NLP", 20),
        ("What is Git?", 39),
    ],
)
def test_best_match_is_correct(vectorizer, question, expected_id):
    matches = find_matches(vectorizer, question)
    assert matches, "expected at least one match"
    assert matches[0]["faq_id"] == expected_id
    assert matches[0]["score"] > 0.9


def test_scores_are_sorted_and_in_range(vectorizer):
    matches = find_matches(vectorizer, "how do I learn python programming", top_k=3)
    assert matches
    scores = [match["score"] for match in matches]
    assert scores == sorted(scores, reverse=True)
    assert all(0 < score <= 1.0 + 1e-9 for score in scores)
    faq_ids = [match["faq_id"] for match in matches]
    assert len(faq_ids) == len(set(faq_ids)), "Each FAQ should appear only once"


# ---------- STAGE 7: RESPONSES ----------

def test_known_question_gets_answer(bot):
    reply = bot.get_response("What is Python?")
    assert reply["status"] == "answer"
    assert "popular programming language" in reply["answer"]
    assert reply["matched_question"] == "What is Python?"


@pytest.mark.parametrize("message", ["", "   ", None, 42])
def test_empty_or_invalid_message(bot, message):
    assert bot.get_response(message)["status"] == "empty"


@pytest.mark.parametrize(
    "message",
    ["hello", "how do I cook pasta", "tell me about cricket", "???"],
)
def test_unrelated_question_gets_fallback(bot, message):
    reply = bot.get_response(message)
    assert reply["status"] == "fallback"
    assert "don't have an answer" in reply["answer"]


def test_reply_always_has_the_same_keys(bot):
    keys = {"status", "answer", "score", "matched_question", "category", "related"}
    for message in ["What is Python?", "hello", ""]:
        assert set(bot.get_response(message)) == keys


def test_very_long_message_does_not_crash(bot):
    reply = bot.get_response("python " * 1000)
    assert reply["status"] in ("answer", "fallback")


def test_repeated_question_gives_same_answer(bot):
    assert bot.get_response("what is python") == bot.get_response("what is python")


def test_case_and_punctuation_do_not_matter(bot):
    loud = bot.get_response("WHAT IS PYTHON???")
    quiet = bot.get_response("what is python")
    assert loud["answer"] == quiet["answer"]


# ---------- THRESHOLD ----------

@pytest.mark.parametrize("bad_value", [-0.1, 1.5, "abc", None, True])
def test_bad_threshold_is_rejected(bad_value):
    with pytest.raises(ValueError):
        FAQChatbot(threshold=bad_value)


def test_higher_threshold_never_gives_more_answers():
    local_bot = FAQChatbot()
    questions = [
        "What is Python?",
        "python programming",
        "how to learn python",
        "machine",
        "data",
        "hello",
    ]
    answered_counts = []
    for threshold in (0.0, 0.3, 0.6, 0.95):
        local_bot.set_threshold(threshold)
        answered = sum(
            local_bot.get_response(question)["status"] == "answer"
            for question in questions
        )
        answered_counts.append(answered)
    assert answered_counts == sorted(answered_counts, reverse=True)


# ---------- WHOLE DATASET ----------

def test_suggested_questions_all_get_answers(bot):
    suggestions = bot.suggested_questions(count=4)
    assert len(suggestions) == 4
    assert len(set(suggestions)) == 4
    for question in suggestions:
        reply = bot.get_response(question)
        assert reply["status"] == "answer"
        assert reply["matched_question"] == question


def test_every_main_question_returns_its_own_faq(bot):
    wrong = []
    for faq in load_faqs():
        reply = bot.get_response(faq["question"])
        if reply["matched_question"] != faq["question"]:
            wrong.append(
                f"FAQ {faq['id']}: {faq['question']!r} -> {reply['matched_question']!r}"
            )
    assert not wrong, "These questions returned a different FAQ:\n" + "\n".join(wrong)


# ---------- KNOWN LIMITATION (fixed in Stage 10) ----------

@pytest.mark.xfail(
    reason="Known limitation: one known word ('python') is enough to match.",
    strict=False,
)
def test_off_topic_question_with_one_known_word(bot):
    reply = bot.get_response("how do I bake a cake in python")
    assert reply["status"] == "fallback"