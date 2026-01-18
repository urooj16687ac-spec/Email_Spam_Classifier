# app.py
import streamlit as st
import pickle
import os
import re
import string
from nltk.stem.porter import PorterStemmer

# ---------- Text transform (fast, avoids heavy NLTK downloads) ----------
ps = PorterStemmer()
# small built-in stopword list fallback (keeps app lighter)
DEFAULT_STOPWORDS = {
    "a","an","the","is","it","this","that","to","for","and","or","of","in","on","at","by",
    "with","from","as","are","was","were","be","been","have","has","had","you","your","yours"
}

def get_stopwords():
    try:
        # try to import NLTK stopwords if available
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except Exception:
        return DEFAULT_STOPWORDS

STOPWORDS = get_stopwords()

def transform_text(text: str) -> str:
    text = text.lower()
    # remove non-alphanumeric (keep spaces)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    tokens = [ps.stem(tok) for tok in tokens if tok not in STOPWORDS and tok.strip()]
    return " ".join(tokens)


# ---------- Load model & vectorizer with caching ----------
@st.cache_resource
def load_artifacts(vpath="vectorizer.pkl", mpath="model.pkl"):
    if not os.path.exists(vpath) or not os.path.exists(mpath):
        raise FileNotFoundError(f"Missing file(s). Looked for: {vpath}, {mpath}")
    with open(vpath, "rb") as f:
        vectorizer = pickle.load(f)
    with open(mpath, "rb") as f:
        model = pickle.load(f)
    return vectorizer, model

st.title("Email / SMS Spam Classifier")

# allow user to override defaults or upload
st.sidebar.write("Model files (optional)")
uploaded_vec = st.sidebar.file_uploader("Upload vectorizer.pkl", type=["pkl"])
uploaded_model = st.sidebar.file_uploader("Upload model.pkl", type=["pkl"])

# If user uploaded files, use those; otherwise expect them in app dir
if uploaded_vec and uploaded_model:
    try:
        vectorizer = pickle.load(uploaded_vec)
        model = pickle.load(uploaded_model)
        st.success("Loaded uploaded model & vectorizer")
    except Exception as e:
        st.error(f"Failed loading uploaded files: {e}")
        st.stop()
else:
    try:
        vectorizer, model = load_artifacts()
    except FileNotFoundError as e:
        st.error(str(e))
        st.info("You can upload model and vectorizer on the sidebar instead.")
        st.stop()
    except Exception as e:
        st.error(f"Error loading artifacts: {e}")
        st.stop()

# show model info (safe inspection)
try:
    classes = getattr(model, "classes_", None)
    if classes is not None:
        st.sidebar.write("Model classes:", list(classes))
except Exception:
    pass

input_sms = st.text_area("Enter the message here")

if st.button("Predict"):
    if not input_sms.strip():
        st.warning("Please enter a message to predict.")
    else:
        try:
            transformed = transform_text(input_sms)
            vect = vectorizer.transform([transformed])
            pred = model.predict(vect)
            prob = None
            if hasattr(model, "predict_proba"):
                try:
                    prob = model.predict_proba(vect)[0].max()
                except Exception:
                    prob = None

            # Decide mapping: if model.classes_ present, map prediction to label
            label = pred[0]
            label_display = str(label)
            # Common conventions: 1=spam, 0=ham or 'spam'/'ham' strings
            if hasattr(model, "classes_"):
                # if classes contain strings like 'spam' use directly
                label_display = str(label)
            else:
                label_display = "Spam" if label == 1 else "Not Spam"

            st.markdown("### Prediction")
            if str(label).lower() in ("1","spam","true","t"):
                st.header("🚨 Spam")
            elif str(label).lower() in ("0","ham","not spam","false","f"):
                st.header("✅ Not Spam")
            else:
                st.header(label_display)

            if prob is not None:
                st.write(f"Confidence: {prob:.2f}")

            st.write("Transformed text:", transformed)
        except Exception as e:
            st.error("Prediction failed: " + str(e))
