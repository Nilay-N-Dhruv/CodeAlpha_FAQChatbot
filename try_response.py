from chatbot.response import DEFAULT_THRESHOLD, FAQChatbot, confidence_label

bot = FAQChatbot()

SAMPLES = [
    "What is Python?",
    "how to learn python",
    "explain tokenization",
    "python lists",
    "tell me about cricket",
    "hello",
    "",
    "???",
]
THRESHOLDS = [0.2, 0.3, 0.5]

# ---------- PART 1: same question, different thresholds ----------
print("PART 1: how the threshold changes the result")
for question in SAMPLES:
    print(f"\nQuestion: {question!r}")
    for threshold in THRESHOLDS:
        bot.set_threshold(threshold)
        reply = bot.get_response(question)
        score = "-" if reply["score"] is None else f"{reply['score']:.3f}"
        print(f"  threshold {threshold:.1f} -> {reply['status']:8} score {score:>6}  {reply['matched_question'] or ''}")

# ---------- PART 2: talk to the bot ----------
bot.set_threshold(DEFAULT_THRESHOLD)
print("\n" + "=" * 50)
print("PART 2: chat with the bot (threshold", DEFAULT_THRESHOLD, ")")
print("Suggested questions:", bot.suggested_questions())
print("Press Enter on an empty line twice to quit.\n")

empty_count = 0
while True:
    message = input("You: ")
    if not message.strip():
        empty_count += 1
        if empty_count >= 2:
            break
    else:
        empty_count = 0

    reply = bot.get_response(message)

    if reply["status"] == "answer":
        label = confidence_label(reply["score"])
        print(f"Bot [{label}, {reply['score']:.2f}]: {reply['answer']}")
    else:
        print("Bot:", reply["answer"])
        if reply["related"]:
            print("     Related:", reply["related"])
    print()