import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "emotion_pipeline.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

st.set_page_config(page_title="EmotiSense AI | Emotion Intelligence", page_icon="🧠", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;600;700;800&display=swap');
:root { --ink:#172033; --muted:#69758b; --line:#e8ecf4; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:linear-gradient(135deg,#f7f8ff 0%,#f2f7ff 48%,#f8f4ff 100%); color:var(--ink); }
.block-container { padding-top:2rem; max-width:1250px; }
.hero { padding:30px 34px; border-radius:24px; color:white; background:linear-gradient(115deg,#302b83 0%,#5a4de0 52%,#a34ed8 100%); box-shadow:0 18px 45px #5146b52b; margin-bottom:22px; }
.hero h1 {font-family:Manrope,sans-serif; font-size:2.35rem; font-weight:800; margin:0 0 7px 0; color:white;}
.hero p {color:#e7e5ff; margin:0; font-size:1.02rem;}
.eyebrow {text-transform:uppercase;letter-spacing:2px;font-size:.72rem;font-weight:800;color:#d8d5ff;margin-bottom:9px;}
.panel {background:white;border:1px solid var(--line);border-radius:19px;padding:22px 24px;box-shadow:0 8px 28px #25345b0a;}
.metric {background:white;border:1px solid var(--line);border-radius:17px;padding:17px 19px;box-shadow:0 8px 24px #25345b08;}
.metric .k {font-size:.78rem;color:#78839a;font-weight:700;text-transform:uppercase;letter-spacing:.8px;}
.metric .v {font-family:Manrope,sans-serif;font-size:1.8rem;font-weight:800;color:#272c58;margin-top:5px;}
.muted {color:#758198;font-size:.9rem;}
.result {border-radius:18px;padding:22px;background:linear-gradient(120deg,#f0edff,#f3f8ff);border:1px solid #e4defe;}
.stButton>button {border-radius:12px;font-weight:700;border:0;background:linear-gradient(100deg,#5146d8,#8d4bd2);color:white;padding:.65rem 1.2rem;}
.stButton>button:hover {color:white;border:0;filter:brightness(1.07);}
[data-testid="stSidebar"] {background:#171b3b;}
[data-testid="stSidebar"] * {color:#f2f2ff;}
h2,h3 {font-family:Manrope,sans-serif;color:#24294d;}
div[data-testid="stTextArea"] textarea {border-radius:13px;border:1px solid #dfe4f0;}
footer {visibility:hidden;}
</style>
""", unsafe_allow_html=True)

EMOJI = {"joy":"😊","sadness":"😢","anger":"😠","fear":"😨","love":"❤️","surprise":"😲"}

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

def load_metrics():
    if METRICS_PATH.exists():
        try:
            return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}

model = load_model()
metrics = load_metrics()

with st.sidebar:
    st.markdown("## 🧠 EmotiSense AI")
    st.caption("NLP-powered emotion intelligence")
    st.markdown("---")
    page = st.radio("NAVIGATION", ["Live Predictor", "Model Insights", "About Project"])
    st.markdown("---")
    st.markdown("**Model**")
    st.markdown("Logistic Regression")
    st.markdown("**Features**")
    st.markdown("Word uni-grams + bi-grams")
    st.markdown("TF-IDF weighted")
    st.markdown("---")
    st.caption("Academic portfolio project • Streamlit")

st.markdown("""
<div class="hero">
  <div class="eyebrow">NATURAL LANGUAGE PROCESSING • MACHINE LEARNING</div>
  <h1>Understand the emotion behind words.</h1>
  <p>Analyze a text message and discover the emotion it most strongly expresses.</p>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error("The trained model has not been added yet.")
    st.markdown("""
    **Setup required:** place your original `train.txt` dataset inside the `data/` folder, then run:
    ```bash
    python train.py
    ```
    This creates `models/emotion_pipeline.joblib`. Restart Streamlit after training.
    """)
    st.stop()

if page == "Live Predictor":
    left, right = st.columns([1.25, .75], gap="large")
    with left:
        st.markdown("### ✍️ Live emotion analysis")
        st.markdown('<div class="muted">Enter a sentence, review the prediction, and explore the model confidence.</div>', unsafe_allow_html=True)
        text_input = st.text_area("Your text", height=175, placeholder="Example: I feel so grateful for the people who support me every day...")
        samples = {
            "Joy": "I am so happy today because everything is finally going well.",
            "Sadness": "I feel lonely and I miss the people I used to spend time with.",
            "Anger": "I am extremely frustrated with the way this situation was handled.",
            "Fear": "I am worried about what might happen tomorrow.",
            "Love": "I love spending time with my family and close friends.",
            "Surprise": "I never expected such an amazing gift. What a surprise!"
        }
        chosen = st.selectbox("Or try a sample sentence", ["Choose a sample..."] + list(samples.keys()))
        if chosen != "Choose a sample...":
            text_input = samples[chosen]
        analyze = st.button("✨ Analyze emotion", use_container_width=True)
    with right:
        st.markdown("### 📌 How it works")
        st.markdown("""
        <div class="panel">
        <b>01 · Text cleaning</b><p class="muted">Normalize text, remove punctuation, numbers and stopwords.</p>
        <b>02 · Feature extraction</b><p class="muted">Convert words and two-word phrases into TF-IDF features.</p>
        <b>03 · Classification</b><p class="muted">Logistic Regression estimates the most likely emotion class.</p>
        </div>
        """, unsafe_allow_html=True)
        st.write("")
        st.markdown('<div class="metric"><div class="k">Emotion categories</div><div class="v">06</div><div class="muted">Joy · Sadness · Anger · Fear · Love · Surprise</div></div>', unsafe_allow_html=True)

    if analyze:
        if not text_input.strip():
            st.warning("Please enter a sentence before analyzing.")
        else:
            pred = model.predict([text_input])[0]
            probs = model.predict_proba([text_input])[0]
            classes = model.classes_
            confidence = float(max(probs))
            emoji = EMOJI.get(str(pred).lower(), "💬")
            st.markdown("---")
            st.markdown("### 🎯 Prediction result")
            a, b = st.columns([.8, 1.2])
            with a:
                st.markdown(f"""
                <div class="result">
                  <div class="muted">PREDICTED EMOTION</div>
                  <div style="font-size:3rem;margin:8px 0">{emoji}</div>
                  <div style="font-family:Manrope;font-size:2rem;font-weight:800;color:#302b83;text-transform:capitalize">{pred}</div>
                  <div class="muted">Top class confidence: {confidence:.1%}</div>
                </div>""", unsafe_allow_html=True)
            with b:
                chart_df = pd.DataFrame({"Emotion":[str(c).title() for c in classes], "Probability":probs})
                chart_df = chart_df.sort_values("Probability", ascending=True)
                fig = px.bar(chart_df, x="Probability", y="Emotion", orientation="h",
                             color="Probability", color_continuous_scale=["#b9c7ff","#6a59df"])
                fig.update_layout(height=260, margin=dict(l=5,r=10,t=10,b=5), paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False,
                                  xaxis=dict(range=[0,1],tickformat=".0%",title="Predicted probability"),
                                  yaxis_title="")
                st.plotly_chart(fig, use_container_width=True)
            st.caption("Model probabilities are estimates, not psychological diagnoses. The model may be uncertain for short, sarcastic, ambiguous, or out-of-domain text.")

elif page == "Model Insights":
    st.markdown("### 📊 Model performance")
    if metrics:
        c1,c2,c3,c4 = st.columns(4)
        for col, label, value in zip([c1,c2,c3,c4], ["Test accuracy","Training rows","Test rows","Emotion classes"],
                                     [f"{metrics.get('accuracy',0):.2%}", metrics.get("train_rows","—"),
                                      metrics.get("test_rows","—"), metrics.get("class_count","—")]):
            with col:
                st.markdown(f'<div class="metric"><div class="k">{label}</div><div class="v">{value}</div></div>', unsafe_allow_html=True)
        st.write("")
        if metrics.get("classification_report"):
            report = pd.DataFrame(metrics["classification_report"]).T
            st.markdown("#### Classification report")
            st.dataframe(report.style.format(precision=3), use_container_width=True)
        st.caption("Metrics are generated by train.py from the held-out test split. Re-train to refresh this page.")
    else:
        st.info("No metrics report found. Run `python train.py` to generate evaluation results.")
    st.markdown("#### Model design")
    st.markdown("- Text representation: CountVectorizer with unigram and bigram features, followed by TF-IDF weighting.")
    st.markdown("- Classifier: Multinomial Logistic Regression.")
    st.markdown("- Evaluation: held-out test set; see the report above.")

else:
    st.markdown("### 🧩 About EmotiSense AI")
    st.markdown("""
    EmotiSense AI is an NLP text-classification application that predicts one of six emotion labels from an English sentence.

    **Classes:** sadness, anger, love, surprise, fear, and joy.

    **Project workflow**
    1. Load labelled text data.
    2. Clean and normalize text.
    3. Extract unigram and bigram features.
    4. Apply TF-IDF weighting.
    5. Train and evaluate a Logistic Regression classifier.
    6. Serve predictions through an interactive Streamlit interface.

    **Responsible use:** This is an educational machine-learning classifier. It detects patterns associated with labels in its training data; it cannot reliably determine a person's actual mental state and should not be used for clinical, hiring, or other high-stakes decisions.
    """)
    st.markdown("#### Technology stack")
    st.markdown("Python · Pandas · NLTK · Scikit-learn · Joblib · Plotly · Streamlit")
