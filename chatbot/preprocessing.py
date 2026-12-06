"""Text preprocessing for the FAQ chatbot.

Pipeline:  lowercase -> remove punctuation -> tokenize
           -> remove stop words -> lemmatize
"""

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def _ensure_nltk_data():
    """Download the NLTK data we need if it is missing (needs internet)."""
    checks = [
        (["punkt", "punkt_tab"], lambda: word_tokenize("test")),
        (["stopwords"], lambda: stopwords.words("english")),
        (["wordnet"], lambda: WordNetLemmatizer().lemmatize("test")),
    ]
    for packages, test in checks:
        try:
            test()  # if this works, the data is already installed
        except LookupError:
            for package in packages:
                nltk.download(package, quiet=True)


_ensure_nltk_data()

# A set gives very fast "is this word in the list?" checks
# Extra "filler" words people use when asking questions. They say nothing
# about the topic, so we treat them as stop words too.
EXTRA_STOP_WORDS = {
    "tell", "explain", "define", "describe", "please",
    "give", "show", "know", "want", "need", "mean", "meaning",
}

STOP_WORDS = set(stopwords.words("english")) | EXTRA_STOP_WORDS

_lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """Lowercase the text and remove punctuation and special characters.

    "What is Python?!"  ->  "what is python"
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = text.replace("\u2019", "'")      # curly apostrophe -> normal one
    text = re.sub(r"'s\b", "", text)        # "python's" -> "python"
    text = text.replace("'", "")            # "don't" -> "dont"
    text = re.sub(r"[^a-z0-9\s]", " ", text)  # keep only letters, digits, spaces
    text = re.sub(r"\s+", " ", text)        # many spaces -> one space
    return text.strip()


def tokenize(text):
    """Split text into a list of words (tokens) using NLTK.

    "what is python"  ->  ["what", "is", "python"]
    """
    return word_tokenize(text)


def remove_stop_words(tokens):
    """Remove very common words such as "is", "the", "a".

    ["what", "is", "python"]  ->  ["python"]
    """
    return [token for token in tokens if token not in STOP_WORDS]


def lemmatize_tokens(tokens):
    """Turn each word into its base form.

    ["python", "dictionaries"]  ->  ["python", "dictionary"]
    """
    return [_lemmatizer.lemmatize(token) for token in tokens]


def preprocess(text):
    """Run all steps and return a list of clean tokens."""
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    tokens = remove_stop_words(tokens)
    return lemmatize_tokens(tokens)


def preprocess_to_string(text):
    """Same as preprocess(), but joins the tokens into one string.

    scikit-learn's TF-IDF (Stage 5) works with strings, so we use this one there.
    """
    return " ".join(preprocess(text))