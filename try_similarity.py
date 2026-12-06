import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from chatbot.preprocessing import preprocess_to_string
from chatbot.similarity import find_matches
from chatbot.vectorizer import FAQVectorizer

# ---------- PART 1: the tiny example from the lesson ----------
print("PART 1: tiny example, user asks 'python'")
docs = ["python", "learn python", "machine learning"]
tfidf = TfidfVectorizer()
matrix = tfidf.fit_transform(docs)
user = tfidf.transform(["python"])

sklearn_scores = cosine_similarity(user, matrix).flatten()
user_array = user.toarray()[0]

for doc, row, score in zip(docs, matrix.toarray(), sklearn_scores):
    # Doing the formula by hand: dot product / (length A * length B)
    dot = float(np.dot(user_array, row))
    lengths = float(np.linalg.norm(user_array) * np.linalg.norm(row))
    by_hand = dot / lengths
    print(f"  {doc:18} sklearn = {score:.3f}   by hand = {by_hand:.3f}")

# ---------- PART 2: the real chatbot data ----------
print("\nPART 2: real FAQs (empty line to quit)")
fv = FAQVectorizer()
print(f"Loaded {len(fv.entries)} question variants.")

while True:
    question = input("\nYou type: ")
    if not question.strip():
        break

    print("Cleaned as:", repr(preprocess_to_string(question)))
    matches = find_matches(fv, question, top_k=3)

    if not matches:
        print("No match found (empty, or no known words).")
        continue

    for rank, match in enumerate(matches, start=1):
        print(f"  #{rank}  score {match['score']:.3f}  |  {match['question']}")
        print(f"       matched on: {match['matched_variant']}")