"""FAQ Chatbot: a simple chat screen.

Run with:  streamlit run app.py
"""

import streamlit as st

from chatbot.response import FAQChatbot, confidence_label

st.set_page_config(page_title="FAQ Chatbot", page_icon="🤖", layout="centered")

WELCOME = (
    "Hi! Ask me about Python, AI, machine learning, data science, or tools "
    "like Git. Pick a suggestion or type your own question below."
)


# ---------- LOAD THE CHATBOT (once) ----------

@st.cache_resource(show_spinner="Loading chatbot...")
def load_chatbot():
    return FAQChatbot()


try:
    bot = load_chatbot()
except Exception as error:
    st.error(f"Could not start the chatbot: {error}")
    st.info("Check that data/faqs.json exists and is valid (run check_faqs.py).")
    st.stop()


# ---------- THE APP'S NOTEBOOK (session state) ----------

if "messages" not in st.session_state:
    st.session_state.messages = []  # the chat history
if "pending" not in st.session_state:
    st.session_state.pending = None  # a suggestion button that was clicked


def use_suggestion(question):
    st.session_state.pending = question


def clear_chat():
    st.session_state.messages = []
    st.session_state.pending = None


# ---------- HANDLE A NEW QUESTION ----------

typed = st.chat_input("Type your question here...", max_chars=500)
question = st.session_state.pending or typed
st.session_state.pending = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    try:
        reply = bot.get_response(question)
    except Exception:
        reply = {
            "status": "error",
            "answer": "Something went wrong. Please try again.",
            "score": None,
            "matched_question": None,
            "category": None,
            "related": [],
        }

    st.session_state.messages.append(
        {"role": "assistant", "content": reply["answer"], "reply": reply}
    )


# ---------- HEADER ----------

title_column, button_column = st.columns([4, 1], vertical_alignment="center")
title_column.title("🤖 FAQ Chatbot")
if st.session_state.messages:
    button_column.button("🗑️ Clear chat", on_click=clear_chat)


# ---------- CONVERSATION ----------

with st.chat_message("assistant"):
    st.write(WELCOME)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

        reply = message.get("reply")
        if not reply:
            continue
        if reply["status"] == "answer":
            st.caption(f"Confidence: {confidence_label(reply['score'])}")
        elif reply["status"] == "fallback" and reply["related"]:
            st.caption("Maybe you meant: " + " | ".join(reply["related"]))


# ---------- SUGGESTIONS (only while the chat is empty) ----------

if not st.session_state.messages:
    st.write("**Try one of these:**")
    for index, suggestion in enumerate(bot.suggested_questions(count=4)):
        st.button(
            suggestion,
            key=f"suggestion_{index}",
            on_click=use_suggestion,
            args=(suggestion,),
            use_container_width=True,
        )

st.caption("CodeAlpha AI Internship · Task 2 · FAQ Chatbot")