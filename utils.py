import re                # pattern tool, used to clean the text

import numpy as np       # number arrays, used for the prediction math


def basic_clean(text):
    # The exact cleaning the model was trained with
    text = str(text)                          # make sure it is text, even if a value is odd
    text = re.sub(r"<.*?>", " ", text)        # remove HTML tags like <br />
    text = re.sub(r"http\S+", " ", text)      # remove web links
    text = re.sub(r"[^a-zA-Z' ]", " ", text)  # keep only letters, apostrophes and spaces
    text = re.sub(r"\s+", " ", text)          # squeeze repeated spaces into one
    return text.lower().strip()               # lowercase and trim the ends


def predict_sentiment(bundle, vectorizer, texts):
    # Predict the sentiment of a list of raw reviews
    cleaned = [basic_clean(t) for t in texts]       # clean every review the same way as in training
    vectors = vectorizer.transform(cleaned)         # turn the text into numbers

    proba = bundle["model"].predict_proba(vectors)  # three probabilities per review
    adjusted = proba / (bundle["priors"] ** bundle["power"])             # boost the rarer classes
    adjusted = adjusted / adjusted.sum(axis=1, keepdims=True)            # rescale so each row adds up to 1

    labels = bundle["model"].classes_[np.argmax(adjusted, axis=1)]       # the winning class for each review
    confidence = adjusted.max(axis=1)                                    # the score of the winning class
    return labels, confidence, adjusted