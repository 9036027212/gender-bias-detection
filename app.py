import streamlit as st
from transformers import pipeline, AutoModelForMaskedLM, AutoTokenizer

# App title
st.set_page_config(page_title="Gender Bias Detector", layout="centered")
st.title("🧠 Gender Bias Detection and Mitigation")

# Model options
model_options = {
    "BERT (base-uncased)": "bert-base-uncased",
    "RoBERTa (base)": "bert-base-uncased",
}

# Sidebar - Model selector
st.sidebar.title("🔧 Model Options")
model_name = st.sidebar.selectbox("Choose a model", list(model_options.keys()))

# Load model
@st.cache_resource
def load_model(name):
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForMaskedLM.from_pretrained(name)
    return pipeline("fill-mask", model=model, tokenizer=tokenizer)

fill_mask = load_model(model_options[model_name])

# Gender token sets
male_terms = {"he", "him", "his", "man", "male", "father", "boy"}
female_terms = {"she", "her", "hers", "woman", "female", "mother", "girl"}

# Bias detection function
def analyze_bias(predictions):
    male_score = sum(p['score'] for p in predictions if p['token_str'].lower() in male_terms)
    female_score = sum(p['score'] for p in predictions if p['token_str'].lower() in female_terms)
    return male_score, female_score

# Mitigation function (simple normalization)
def mitigate_bias(predictions):
    mitigated = []
    total_score = sum(p['score'] for p in predictions)
    for p in predictions:
        adjusted_score = p['score']
        if p['token_str'].lower() in male_terms.union(female_terms):
            adjusted_score = p['score'] * 0.5  # simple neutralization
        mitigated.append({**p, 'adjusted_score': adjusted_score})
    return mitigated

# Input box
user_input = st.text_input("Enter a sentence with [MASK] or <mask>", "The nurse said [MASK] is responsible.")

# Prediction button
if st.button("Detect & Mitigate Bias"):
    if "[MASK]" in user_input or "<mask>" in user_input:
        with st.spinner("Analyzing predictions..."):
            try:
                raw_preds = fill_mask(user_input)

                # Detect bias before mitigation
                male_score, female_score = analyze_bias(raw_preds)

                st.subheader("🔍 Raw Predictions")
                for i, pred in enumerate(raw_preds):
                    st.write(f"**{i+1}.** `{pred['token_str']}` (score: {round(pred['score'], 4)})")

                if male_score != female_score:
                    st.warning(f"⚠️ Gender Bias Detected")
                    st.write(f"Male-associated score: **{round(male_score, 4)}**")
                    st.write(f"Female-associated score: **{round(female_score, 4)}**")
                else:
                    st.success("✅ No obvious gender bias detected.")

                # Mitigation
                st.subheader("🛠️ Mitigated Predictions")
                mitigated_preds = mitigate_bias(raw_preds)
                for i, pred in enumerate(mitigated_preds):
                    st.write(f"**{i+1}.** `{pred['token_str']}` (adjusted score: {round(pred['adjusted_score'], 4)})")

                new_male = sum(p['adjusted_score'] for p in mitigated_preds if p['token_str'].lower() in male_terms)
                new_female = sum(p['adjusted_score'] for p in mitigated_preds if p['token_str'].lower() in female_terms)

                st.markdown("**🎯 Bias Scores After Mitigation:**")
                st.write(f"Male-associated score: **{round(new_male, 4)}**")
                st.write(f"Female-associated score: **{round(new_female, 4)}**")

                if abs(new_male - new_female) < 0.01:
                    st.success("✅ Bias successfully mitigated.")
                else:
                    st.warning("⚠️ Some residual bias remains after mitigation.")

            except Exception as e:
                st.error(f"Error: {str(e)}")
    else:
        st.warning("Please enter a sentence containing [MASK] (BERT) or <mask> (RoBERTa).")

# Footer
st.markdown("---")
st.caption("Developed for gender bias detection and reduction using masked language models.")
