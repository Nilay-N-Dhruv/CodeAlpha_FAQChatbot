# 🤖 FAQ Chatbot

**An FAQ chatbot that understands questions using NLP, TF-IDF, and cosine similarity.**

Built for the **CodeAlpha Artificial Intelligence Internship, Task 2**.

---

## Project Overview

This chatbot answers questions from a list of FAQs (Frequently Asked Questions). When a user types a question, the bot cleans the text, converts it into numbers with **TF-IDF**, compares it with every stored FAQ using **cosine similarity**, and shows the answer of the closest FAQ. If nothing is similar enough, it politely says it doesn't know.

It does **not** generate new text. It is not a generative AI model. It only returns answers that are stored in the FAQ file, which keeps replies reliable and predictable.

The sample dataset covers **Python, Artificial Intelligence, Machine Learning, Data Science, and developer tools**.

## Project Objectives

1. Collect FAQs (questions and answers) on a topic.
2. Preprocess text with NLTK: cleaning and tokenization.
3. Match a user's question with the most similar FAQ using cosine similarity.
4. Show the best matching answer as a chatbot reply.
5. Provide a simple, interactive chat interface.

## Features

- Simple chat screen with message bubbles and a chat input box
- Welcome message and four suggested questions
- Chat history during the session, with a **Clear chat** button
- Text cleaning, tokenization, stop-word removal, and lemmatization (NLTK)
- TF-IDF vectorization and cosine similarity (scikit-learn)
- Confidence label (**High / Medium / Low**) under each answer
- Configurable **similarity threshold**
- Polite fallback reply when no FAQ matches (no made-up answers)
- "Maybe you meant..." hints with the fallback reply
- Handles empty messages and very long messages
- FAQs stored in a JSON file: add, edit, or remove FAQs without changing any code
- Automated tests with pytest

## Technologies Used

|      Area        |                        Technology                            | 
|------------------|--------------------------------------------------------------|
| Language         |                        Python 3.9+                           |
| NLP              |           NLTK (tokenizing, stop words, lemmatizing)         |
| Machine learning | scikit-learn (`TfidfVectorizer`, `cosine_similarity`), NumPy |
| Interface        |                           Streamlit                          |
| Data             |                              JSON                            |
| Testing          |                             pytest                           |
| Version control  |                           Git, GitHub                        |

## How the Chatbot Works

```
FAQ file (faqs.json)                    User types a question
        │                                        │
        ▼                                        ▼
  1. Clean the FAQ questions             1. Clean the question
     (same steps for both)                  (same steps)
        │                                        │
        ▼                                        ▼
  2. TF-IDF: questions → numbers         2. TF-IDF: question → numbers
        │                                        │
        └──────────────┬─────────────────────────┘
                       ▼
        3. Cosine similarity: compare the user's numbers
           with every FAQ's numbers
                       ▼
        4. Pick the highest score
                       ▼
          score ≥ threshold? ── yes ──► show that FAQ's answer
                       │
                       no
                       ▼
          "Sorry, I don't have an answer for that yet."
```

## NLP Workflow

| Step | What it does | Example |
|-----------------------------------|------------------------------------------|--------------------------------------------------------------------|
| 1. Lowercase                      | Makes capital and small letters the same |                            `Python` → `python`                     |
| 2. Remove punctuation             | Removes `? ! , .` and special characters |                             `python?!` → `python`                  |
| 3. Tokenize                       | Splits text into words (NLTK)            |                       `"learn python"` → `["learn", "python"]`     |
| 4. Remove stop words              | Drops common words like "is" and "the"   |                     `["what", "is", "python"]` → `["python"]`      |
                                      plus filler words like "tell" and "explain"
| 5. Lemmatize                      | Turns words into their base form         |                          `dictionaries` → `dictionary`             |
| 6. TF-IDF                         | Scores each word: frequent in the question|                      `"learn python"` → `[0.80, 0.60]`            |
                                      but rare across FAQs means more important 
| 7. Cosine similarity              | Measures how alike two vectors are, from 0 to 1|               `0.0` = nothing in common, `1.0` = identical   |

**Each FAQ can have alternate questions.** Every main question and every alternate question becomes its own row for matching, and all of them return the same answer. This helps the bot match differently worded questions.

## Project Folder Structure

```
CodeAlpha_FAQChatbot/
├── app.py                  # Streamlit chat screen
├── requirements.txt        # Python packages
├── pytest.ini              # Test settings
├── check_faqs.py           # Checks that faqs.json is valid
├── README.md               # This file
├── .gitignore              # Files Git should ignore
├── data/
│   └── faqs.json           # The FAQ dataset
├── chatbot/
│   ├── __init__.py         # Makes this folder a Python package
│   ├── preprocessing.py    # Cleaning, tokenizing, stop words, lemmatizing
│   ├── vectorizer.py       # Loads FAQs and builds TF-IDF
│   ├── similarity.py       # Cosine similarity and best match
│   └── response.py         # Threshold, fallback reply, FAQChatbot class
├── tests/
│   ├── test_chatbot.py     # Tests for the chatbot logic
│   └── test_app.py         # Tests for the Streamlit screen
└── screenshots/            # Images for this README
```

The `try_*.py` and `setup_check.py` files used while learning are small helper scripts. They are not needed to run the chatbot.

## Installation

### Requirements

- Python 3.9 or newer
- Git
- Internet connection for the first run (NLTK downloads a few small data files once)

### Steps (Windows PowerShell)

1. **Download the project**

   ```
   [git clone https://github.com/YOUR_USERNAME/CodeAlpha_FAQChatbot.git](https://github.com/Nilay-N-Dhruv/CodeAlpha_FAQChatbot.git)
   cd CodeAlpha_FAQChatbot
   ```

2. **Create a virtual environment**

   ```
   python -m venv venv
   ```

3. **Activate it**

   ```
   venv\Scripts\activate
   ```

   If PowerShell blocks scripts, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

   Mac / Linux: `source venv/bin/activate`

4. **Install the packages**

   ```
   pip install -r requirements.txt
   ```

## How to Run

```
streamlit run app.py
```

Then open **http://localhost:8501** in your browser if it doesn't open automatically. Press `Ctrl + C` in the terminal to stop the app.

## Sample Questions

Try these in the chat box:

| You ask | What should happen |
|---|---|
| `What is Python?` | Shows the answer about Python |
| `how to learn python` | Shows the "How can I learn Python?" answer |
| `explain tokenization` | Shows the answer about tokenization |
| `what is a neural network` | Shows the neural network answer |
| `how do I cook pasta` | Polite fallback: "Sorry, I don't have an answer for that yet..." |
| *(empty message)* | The bot asks you to type a question |

Exact confidence labels depend on your dataset and threshold.

## Adding, Editing, and Removing FAQs

Everything lives in `data/faqs.json`. No code changes are needed.

Each FAQ looks like this:

```json
{
  "id": 45,
  "category": "Python",
  "question": "What is a module in Python?",
  "alternate_questions": ["How do I import code in Python"],
  "answer": "A module is a Python file that contains code you can reuse. You load it with the import keyword."
}
```

- **Add:** copy a block, give it a new unique `id`, and fill in the fields.
- **Edit:** change the `question`, `alternate_questions`, or `answer` text.
- **Remove:** delete the whole `{ ... }` block.
- Keep the JSON valid: double quotes, commas between blocks, and no comma after the last one.

Then check the file and restart the app:

```
python check_faqs.py
streamlit run app.py
```

## Changing the Similarity Threshold

The threshold is the minimum score needed before the bot shows an answer. The default is **0.30**, set by `DEFAULT_THRESHOLD` in `chatbot/response.py`.

| Threshold | Effect |
|---|---|
| Lower (e.g. 0.15) | Answers more questions, but more answers may be wrong |
| Higher (e.g. 0.60) | More reliable answers, but more "I don't know" replies |

## Running the Tests

```
pytest
```

The tests cover text cleaning, the dataset, TF-IDF, cosine similarity, replies, thresholds, and the Streamlit screen (run without a browser).

## Limitations

- **Matches words, not meaning.** TF-IDF compares words. Two questions with the same meaning but no shared words may not match.
- **One known word can be enough.** A question like "how do I bake a cake in python" shares only the word "python" with the FAQs, so it may return a Python answer.
- **Spelling mistakes** are only handled when enough other words still match.
- **English only**, and only as good as the FAQ list.
- **No memory of earlier messages.** Every question is treated on its own.

## Future Improvements

- Better handling of spelling mistakes (for example, character n-gram TF-IDF)
- A check that enough of the user's words are known before answering
- Sentence embeddings for matching by meaning
- A "Was this helpful?" feedback button
- Copy-answer button
- Admin page for editing FAQs inside the app
- Deployment on Streamlit Community Cloud
- Multi-language support

## Internship Information

|                 |                                    |
|-----------------|------------------------------------|
| **Internship**  | CodeAlpha, Artificial Intelligence |
| **Task**        | Task 2: FAQ Chatbot                |
| **Author**      | Nilay Dhruv                        |

- GitHub: https://github.com/Nilay-Dhruv
- LinkedIn: https://www.linkedin.com/in/nilay-dhruv-89837b295

## Acknowledgements

Thanks to [CodeAlpha](https://www.codealpha.tech/) for the internship opportunity, and to the NLTK, scikit-learn, and Streamlit teams for their open-source libraries.
