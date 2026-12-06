from chatbot.preprocessing import (
    clean_text,
    lemmatize_tokens,
    preprocess,
    remove_stop_words,
    tokenize,
)

EXAMPLES = [
    "What is Python?",
    "Can you tell me how to LEARN Python???",
    "What are the Python Dictionaries?",
    "Explain TF-IDF!",
    "What is it?",
    "???",
]


def show_steps(sentence):
    cleaned = clean_text(sentence)
    tokens = tokenize(cleaned)
    no_stop = remove_stop_words(tokens)
    lemmas = lemmatize_tokens(no_stop)

    print("\nOriginal       :", repr(sentence))
    print("1-2. Cleaned   :", repr(cleaned))
    print("3. Tokens      :", tokens)
    print("4. No stopwords:", no_stop)
    print("5. Lemmatized  :", lemmas)


for example in EXAMPLES:
    show_steps(example)

print("\n" + "=" * 50)
print("Now try your own sentences. Press Enter on an empty line to quit.")
while True:
    user_text = input("\nYou type: ")
    if not user_text.strip():
        break
    print("Result:", preprocess(user_text))