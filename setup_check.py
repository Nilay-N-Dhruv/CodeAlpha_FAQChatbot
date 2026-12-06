import nltk
import sklearn
import streamlit

# Data packages our chatbot needs:
#   punkt / punkt_tab : knows how to split text into words (tokenization)
#   stopwords         : list of common words like "is", "the", "a"
#   wordnet           : dictionary used to normalize words (e.g. "languages" -> "language")
PACKAGES = ["punkt", "punkt_tab", "stopwords", "wordnet"]

print("Downloading NLTK data (needs internet)...")
for name in PACKAGES:
    nltk.download(name, quiet=True)

# Now test that each tool really works
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

print("\nLibrary versions")
print("  nltk        :", nltk.__version__)
print("  scikit-learn:", sklearn.__version__)
print("  streamlit   :", streamlit.__version__)

print("\nTokenizer test :", word_tokenize("what is python"))
print("Stop words     :", len(stopwords.words("english")), "English stop words loaded")
print("Lemmatizer test:", WordNetLemmatizer().lemmatize("languages"))

print("\nSetup complete!")