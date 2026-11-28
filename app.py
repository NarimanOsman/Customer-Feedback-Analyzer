# ============================================================
# Customer Feedback Analyzer - Streamlit app
# Loads the saved model (model/sentiment_bundle.joblib) and the
# vectorizer (model/vectorizer.joblib) and lets a user analyze
# one review or a whole JSON/CSV file of reviews.
# ============================================================

from pathlib import Path          # builds file paths that work on any computer or server
from collections import Counter   # counts how often each word appears

import joblib                     # loads the saved model files
import pandas as pd               # tables (DataFrames)
import streamlit as st            # the web app library
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # filler words, used ONLY for the word charts

from utils import basic_clean, predict_sentiment  # the same cleaning + prediction code used in the notebook

# ------------------------------------------------------------
# Settings
# ------------------------------------------------------------
BASE = Path(__file__).parent      # the folder that contains app.py, so paths work locally and when deployed
MAX_REVIEWS = 50000               # upper limit per analysis, so a free server does not run out of memory
EMOJI = {"positive": "😊", "neutral": "😐", "negative": "😞"}  # a face for each sentiment
ORDER = ["positive", "neutral", "negative"]                    # fixed order used everywhere in the app

# Browser tab title/icon and full-width layout. Must be the first Streamlit command.
st.set_page_config(page_title="Customer Feedback Analyzer", page_icon="💬", layout="wide")

# ------------------------------------------------------------
# Look and feel: gray #282d31, silver #D9DADC, yellow #FFC93C
# (the base colors are also set in .streamlit/config.toml; this CSS styles the details)
# ------------------------------------------------------------
st.markdown("""
<style>
/* Page spacing, and hide the small "Made with Streamlit" footer */
.block-container { padding-top: 2rem; max-width: 1200px; }
footer { visibility: hidden; }

/* Hero banner at the top of the page */
.hero {
    background: linear-gradient(135deg, #353b41 0%, #282d31 100%);
    border: 1px solid #3f464c;
    border-left: 8px solid #FFC93C;
    border-radius: 16px;
    padding: 28px 32px;
    margin-bottom: 26px;
}
.hero h1 { color: #FFC93C; margin: 0 0 8px 0; padding: 0; font-size: 2.4rem; }
.hero p  { color: #D9DADC; margin: 0; font-size: 1.1rem; }

/* Tabs */
button[data-baseweb="tab"] p { font-size: 1.05rem; font-weight: 600; }

/* Main (primary) button: yellow with dark text so it is easy to read */
button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background-color: #FFC93C; border: none; border-radius: 10px;
    padding: 0.55rem 1.4rem;
}
button[kind="primary"] p, button[data-testid="stBaseButton-primary"] p {
    color: #282d31 !important; font-weight: 700;
}
button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
    background-color: #ffd96b;
}

/* Download buttons: yellow outline, fill on hover */
[data-testid="stDownloadButton"] button {
    background-color: transparent; border: 2px solid #FFC93C; border-radius: 10px;
}
[data-testid="stDownloadButton"] button p { color: #FFC93C; font-weight: 600; }
[data-testid="stDownloadButton"] button:hover { background-color: #FFC93C; }
[data-testid="stDownloadButton"] button:hover p { color: #282d31; }

/* File upload box */
[data-testid="stFileUploaderDropzone"] {
    background-color: #33393e; border: 2px dashed #FFC93C; border-radius: 14px;
}

/* Summary cards */
[data-testid="stMetric"] {
    background-color: #33393e; border: 1px solid #3f464c;
    border-top: 4px solid #FFC93C; border-radius: 12px; padding: 16px 20px;
}
[data-testid="stMetricLabel"] { color: #D9DADC; }
[data-testid="stMetricValue"] { color: #FFC93C; font-weight: 700; }

/* Result card for a single review */
.result-card {
    display: flex; align-items: center; gap: 22px;
    background-color: #33393e; border: 1px solid #3f464c;
    border-left: 8px solid #FFC93C; border-radius: 14px;
    padding: 22px 28px; margin: 16px 0;
}
.result-emoji { font-size: 3.4rem; line-height: 1; }
.result-label { color: #FFC93C; font-size: 2rem; font-weight: 700; }
.result-conf  { color: #D9DADC; font-size: 1.05rem; }

/* Section headings in silver */
h2, h3 { color: #D9DADC; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------
# Loading the model (runs once, then Streamlit remembers it)
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    bundle = joblib.load(BASE / "model" / "sentiment_bundle.joblib")   # model + class shares + correction power
    vectorizer = joblib.load(BASE / "model" / "vectorizer.joblib")     # turns text into numbers
    return bundle, vectorizer


try:
    bundle, vectorizer = load_model()
except FileNotFoundError:
    # Friendly message instead of a crash if the model files are missing from the project
    st.error("Model files not found. Make sure model/sentiment_bundle.joblib and "
             "model/vectorizer.joblib are in the project folder.")
    st.stop()


# ------------------------------------------------------------
# Helper functions
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def analyze(texts):
    # Predict many reviews at once. cache_data remembers the result, so filtering the
    # table or downloading the CSV does not re-run the (slow) prediction.
    labels, confidence, _ = predict_sentiment(bundle, vectorizer, texts)
    return labels, confidence


def top_words(texts, n=10):
    # Find the n most common meaningful words in a group of reviews
    words = []
    for text in texts:
        for w in basic_clean(text).split():
            if len(w) > 2 and w not in ENGLISH_STOP_WORDS:   # skip very short words and filler words
                words.append(w)
    common = Counter(words).most_common(n)                   # list of (word, count) pairs
    return pd.DataFrame(common, columns=["word", "count"]).set_index("word")


def read_uploaded(file):
    # Read an uploaded JSON or CSV file into a table
    if file.name.lower().endswith(".json"):
        try:
            return pd.read_json(file)                        # normal JSON (a list of records)
        except ValueError:
            file.seek(0)                                     # go back to the start of the file
            return pd.read_json(file, lines=True)            # JSON Lines (one record per line)
    return pd.read_csv(file, encoding_errors="replace")      # CSV; odd characters are replaced, not fatal


def render_file_tab():
    # Everything inside the "Analyze a file" tab. Using "return" here (instead of st.stop)
    # ends only this tab, so the other tabs still show.
    st.write("Upload a JSON or CSV file with one review per row. "
             "The app finds the review column for you.")

    # Offer the small sample file so a visitor with no data can try the app
    sample_path = BASE / "data" / "sample_reviews.json"
    if sample_path.exists():
        st.download_button("Download a sample file to try", sample_path.read_bytes(),
                           "sample_reviews.json", "application/json")

    uploaded = st.file_uploader("Upload reviews", type=["json", "csv"])
    if uploaded is None:
        return                                               # nothing uploaded yet

    try:
        data = read_uploaded(uploaded)
    except Exception:
        st.error("Could not read this file. Please upload a valid JSON or CSV file.")
        return

    # Columns that contain text (numbers like Score are skipped)
    text_columns = [c for c in data.columns if pd.api.types.is_string_dtype(data[c])]
    if len(text_columns) == 0:
        st.error("No text column found in this file.")
        return

    # Preselect "Text" (the dataset's review column) if present; the user can change it
    default_index = text_columns.index("Text") if "Text" in text_columns else 0
    column = st.selectbox("Which column contains the reviews?", text_columns, index=default_index)

    # Keep only real reviews: drop missing and blank values
    reviews = data[column].dropna().astype(str)
    reviews = reviews[reviews.str.strip() != ""]
    if len(reviews) == 0:
        st.error("That column has no reviews.")
        return
    if len(reviews) > MAX_REVIEWS:
        st.info("Only the first " + format(MAX_REVIEWS, ",") + " reviews were analyzed.")
        reviews = reviews.head(MAX_REVIEWS)

    # Predict every review
    with st.spinner("Analyzing " + format(len(reviews), ",") + " reviews..."):
        labels, confidence = analyze(reviews.tolist())

    # Result table: the review, its sentiment and the confidence in percent
    results = pd.DataFrame({
        "review": reviews.values,
        "sentiment": labels,
        "confidence_%": (confidence * 100).round(1),
    })

    # Count reviews per sentiment, in a fixed order (0 if a sentiment has none)
    counts = results["sentiment"].value_counts().reindex(ORDER, fill_value=0)
    total = int(counts.sum())

    # Summary cards
    st.subheader("Summary of " + format(total, ",") + " reviews")
    for col, name in zip(st.columns(3), ORDER):
        share = counts[name] / total * 100
        col.metric(EMOJI[name] + " " + name.capitalize(), format(int(counts[name]), ","))
        col.caption(str(round(share, 1)) + "% of reviews")
    st.bar_chart(counts, color="#FFC93C")

    # What customers complain about / like
    left, right = st.columns(2)
    with left:
        st.subheader("Common words in negative reviews")
        negative_reviews = results.loc[results["sentiment"] == "negative", "review"]
        if len(negative_reviews) > 0:
            st.bar_chart(top_words(negative_reviews), color="#D9DADC")
    with right:
        st.subheader("Common words in positive reviews")
        positive_reviews = results.loc[results["sentiment"] == "positive", "review"]
        if len(positive_reviews) > 0:
            st.bar_chart(top_words(positive_reviews), color="#FFC93C")

    # Table of all reviews, with a filter
    st.subheader("Review details")
    view = st.selectbox("Show", ["all"] + ORDER)
    shown = results if view == "all" else results[results["sentiment"] == view]
    st.dataframe(shown)

    # Download the full results
    st.download_button("Download results as CSV",
                       results.to_csv(index=False).encode("utf-8"),
                       "sentiment_results.csv", "text/csv")


# ------------------------------------------------------------
# Page layout
# ------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>💬 Customer Feedback Analyzer</h1>
    <p>Find out what your customers feel. Analyze one review, or upload a whole file of reviews.</p>
</div>
""", unsafe_allow_html=True)

tab_single, tab_file, tab_about = st.tabs(["Single review", "Analyze a file", "About the model"])

# ---------------- Tab 1: single review ----------------
with tab_single:
    review = st.text_area("Paste a customer review", height=150,
                          placeholder="e.g. The coffee was great but the delivery was late")

    if st.button("Analyze review", type="primary"):
        if review.strip() == "":
            st.warning("Please paste a review first.")
        else:
            labels, confidence, scores = predict_sentiment(bundle, vectorizer, [review])
            label = labels[0]
            # Result card: big face, the sentiment name and the confidence
            st.markdown(
                '<div class="result-card">'
                '<div class="result-emoji">' + EMOJI[label] + '</div>'
                '<div><div class="result-label">' + label.capitalize() + '</div>'
                '<div class="result-conf">Confidence: ' + str(round(confidence[0] * 100)) + '%</div></div>'
                '</div>',
                unsafe_allow_html=True)

            # Bar chart of the three scores; a mixed review shows spread-out bars
            score_table = pd.DataFrame({"score": scores[0]}, index=bundle["model"].classes_)
            st.bar_chart(score_table, color="#FFC93C")

# ---------------- Tab 2: file upload ----------------
with tab_file:
    render_file_tab()

# ---------------- Tab 3: about ----------------
with tab_about:
    st.write("""
**How it works.** Reviews are cleaned (lowercase, no HTML or punctuation), converted to numbers with TF-IDF
(single words and word pairs), and classified by a calibrated linear SVM trained on about 393,000
unique Amazon food reviews. 4-5 stars were treated as positive, 3 as neutral and 1-2 as negative.

**How accurate is it?** On 78,716 unseen reviews: accuracy 87.7%, macro F1 0.70.
Positive and negative reviews are found reliably. Neutral (mixed) reviews are the hardest class (F1 about 0.41),
because 3-star reviews contain both praise and complaints.

**Limits.** The model learned from product reviews, so it works best on similar text. Sarcasm, very short
messages and other languages may be misjudged. The confidence value is a score, not an exact probability.
""")