
import streamlit as st
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline
)

st.set_page_config(
    page_title="Fake News Generator & Detector",
    page_icon="📰",
    layout="wide"
)

MODEL_PATH = "/content/drive/MyDrive/Fake_News_Project/fake_news_bert"

@st.cache_resource
def load_bert():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model.to(device)
    model.eval()

    return tokenizer, model, device


@st.cache_resource
def load_gpt2():
    device = 0 if torch.cuda.is_available() else -1

    return pipeline(
        "text-generation",
        model="openai-community/gpt2",
        device=device
    )


tokenizer, model, device = load_bert()
generator = load_gpt2()


def predict_news(text):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)[0]

    prediction = int(torch.argmax(probabilities).item())

    return prediction, probabilities.cpu().tolist()


st.title("📰 Fake News Generator & Detector")
st.write("An NLP project using GPT-2 and BERT.")

detector_tab, generator_tab = st.tabs([
    "🔍 Fake News Detector",
    "✍️ Fictional News Generator"
])


with detector_tab:
    st.header("Fake News Detection")

    news_input = st.text_area(
        "Enter news text:",
        height=180
    )

    if st.button("Analyze News"):
        if news_input.strip():
            prediction, probabilities = predict_news(news_input)

            label = "Fake News" if prediction == 0 else "Real News"

            st.subheader("Classification Result")
            st.write(f"Prediction: **{label}**")

            st.write(
                f"Model confidence: "
                f"**{probabilities[prediction] * 100:.2f}%**"
            )

            st.caption(
                "This model predicts dataset-style patterns. "
                "It does not independently verify factual truth."
            )
        else:
            st.warning("Please enter some news text.")


with generator_tab:
    st.header("Fictional News Generation")

    topic = st.text_input("Enter a topic:")

    if st.button("Generate Fictional News"):
        if topic.strip():
            with st.spinner("Generating fictional news..."):
                prompt = (
    f"Write a fictional news report about {topic}. "
    "Create an imaginative headline followed by a short news report. "
    "Include fictional details and an informative journalistic tone."
)

                result = generator(
                    prompt,
                    max_new_tokens=100,
                    num_return_sequences=1,
                    do_sample=True,
                    temperature=0.8,
                    pad_token_id=generator.tokenizer.eos_token_id
                )

            st.warning(
                "AI-generated fictional content — not verified news."
            )

            st.write(result[0]["generated_text"])
        else:
            st.warning("Please enter a topic.")


st.divider()
st.caption("Academic Project | GPT-2 + BERT | Generative AI and NLP")
