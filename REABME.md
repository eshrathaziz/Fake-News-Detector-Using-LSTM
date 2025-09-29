FakeNewsDetector/
│
├─ data/
│   └─ fake_news.csv              # Your dataset (add your CSV here)
│
├─ models/
│   ├─ best_lstm_final.h5         # Placeholder for trained LSTM model
│   └─ tokenizer.joblib           # Placeholder for saved tokenizer
│
├─ notebook/
│   └─ FakeNews_LSTM.ipynb        # Jupyter Notebook for preprocessing, training, and evaluation
│
├─ app/
│   └─ app.py                     # Gradio UI for real-time predictions
│
├─ requirements.txt               # Project dependencies
└─ README.md                      # Project instructions

---

# app/app.py

import gradio as gr
import joblib
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import pad_sequences
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk

nltk.download('stopwords')
nltk.download('wordnet')

# Load model and tokenizer

model = load_model('../models/best_lstm_final.h5')
tokenizer = joblib.load('../models/tokenizer.joblib')
MAX_SEQUENCE_LENGTH = 300
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# Text cleaning function

def clean_text(text):
if not isinstance(text,str):
return ""
text = text.lower()
text = re.sub(r'http\S+|www\S+|https\S+', '', text)
text = re.sub(r'\S+@\S+', '', text)
text = re.sub(r'[^a-z0-9\s]', ' ', text)
text = re.sub(r'\s+', ' ', text).strip()
text = ' '.join([w for w in text.split() if w not in stop_words])
text = ' '.join([lemmatizer.lemmatize(w) for w in text.split()])
return text

# Prediction function

def predict_news(text):
clean = clean_text(text)
seq = tokenizer.texts_to_sequences([clean])
padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
prob = model.predict(padded)[0][0]
label = "REAL" if prob >= 0.5 else "FAKE"
return f"Prediction: {label} | Probability (REAL): {prob:.4f}"

# Gradio Interface

ui = gr.Interface(
fn=predict_news,
inputs=gr.Textbox(lines=10, placeholder="Enter news article text here..."),
outputs="text",
title="Fake News Detector",
description="Enter a news article and the model will predict whether it's FAKE or REAL."
)

ui.launch()

---

# requirements.txt

numpy
pandas
tensorflow>=2.10
scikit-learn
joblib
gradio
nltk
