from sklearn.feature_extraction.text import TfidfVectorizer

from chatbot.preprocessing import preprocess
from chatbot.vectorizer import FAQVectorizer


def top_words(vector_row, feature_names, count=5):
    """Return the highest-scoring words of one vector as (word, score) pairs."""
    scores = vector_row.toarray()[0]
    order = scores.argsort()[::-1]
    return [(feature_names[i], round(float(scores[i]), 3)) for i in order[:count] if scores[i] > 0]


# ---------- PART 1: the tiny example from the lesson ----------
print("PART 1: tiny example")
docs = ["python", "learn python", "machine learning"]
tiny = TfidfVectorizer()
numbers = tiny.fit_transform(docs).toarray()
print("Vocabulary:", list(tiny.get_feature_names_out()))
for doc, row in zip(docs, numbers):
    print(f"  {doc:18}", [round(float(x), 3) for x in row])

# ---------- PART 2: the real FAQ data ----------
print("\nPART 2: real FAQ data")
fv = FAQVectorizer()
names = fv.vectorizer.get_feature_names_out()

print("Question variants (rows) :", len(fv.entries))
print("Vocabulary size (columns):", fv.vocabulary_size)
print("Matrix shape             :", fv.matrix.shape)

print("\nFirst 3 rows (FAQ 1 and its variants):")
for i in range(3):
    entry = fv.entries[i]
    print(f"  Original : {entry['variant']}")
    print(f"  Cleaned  : {entry['processed']}")
    print(f"  Top words: {top_words(fv.matrix[i], names)}\n")

print("IDF scores (low = common word, high = rare word):")
for word in ["python", "learn", "tokenization", "cosine"]:
    column = fv.vocabulary.get(word)
    if column is None:
        print(f"  {word:14} not in vocabulary")
    else:
        print(f"  {word:14} {fv.vectorizer.idf_[column]:.3f}")

# ---------- PART 3: turn a user question into numbers ----------
print("\nPART 3: try your own question (empty line to quit)")
while True:
    question = input("\nYou type: ")
    if not question.strip():
        break
    vector = fv.transform(question)
    tokens = preprocess(question)
    unknown = [t for t in tokens if t not in fv.vocabulary]
    print("Clean tokens      :", tokens)
    print("Weighted words    :", top_words(vector, names, count=10))
    print("Ignored (unknown) :", unknown)