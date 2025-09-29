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
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = ' '.join([w for w in text.split() if w not in stop_words])
    text = ' '.join([lemmatizer.lemmatize(w) for w in text.split()])
    return text

# Enhanced prediction function
def predict_news(text):
    if not text or text.strip() == "":
        return "⚠️ Please enter some text to analyze.", "", ""
    
    clean = clean_text(text)
    
    if not clean:
        return "⚠️ No valid content found after processing.", "", ""
    
    seq = tokenizer.texts_to_sequences([clean])
    padded = pad_sequences(seq, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
    prob = model.predict(padded, verbose=0)[0][0]
    
    # Determine verdict (using original logic - higher prob means REAL)
    if prob >= 0.7:
        verdict = "✅ REAL NEWS"
        color = "green"
        confidence = "High"
    elif prob >= 0.5:
        verdict = "✅ LIKELY REAL"
        color = "lightgreen"
        confidence = "Moderate"
    elif prob >= 0.3:
        verdict = "⚠️ LIKELY FAKE"
        color = "orange"
        confidence = "Moderate"
    else:
        verdict = "❌ FAKE NEWS"
        color = "red"
        confidence = "High"
    
    # Create detailed result with RAW model output for debugging
    result = f"""
    <div style='padding: 20px; background: linear-gradient(135deg, #f5f5f5 0%, #e8e8e8 100%); border-radius: 10px; border-left: 5px solid {color};'>
        <h2 style='color: {color}; margin: 0 0 15px 0; font-family: "Georgia", serif;'>{verdict}</h2>
        <div style='background: white; padding: 15px; border-radius: 5px; margin: 10px 0;'>
            <p style='margin: 5px 0; font-size: 16px;'><strong>Authenticity Score:</strong> {prob:.2%}</p>
            <p style='margin: 5px 0; font-size: 16px;'><strong>Confidence Level:</strong> {confidence}</p>
            <p style='margin: 5px 0; font-size: 12px; color: #666;'><strong>Raw Model Output:</strong> {prob:.6f}</p>
        </div>
    </div>
    """
    
    # Analysis details
    analysis = f"""
    📊 **Analysis Details:**
    - Original text length: {len(text)} characters
    - Processed text length: {len(clean)} characters
    - Words analyzed: {len(clean.split())} words
    - Unique tokens found: {len([w for w in clean.split() if w in tokenizer.word_index])} words
    """
    
    return result, analysis, prob

# Sample news articles
examples = [
    ["Breaking: Scientists discover new species of deep-sea creature near the Mariana Trench. The bioluminescent organism was found at depths exceeding 8,000 meters during a recent expedition."],
    ["SHOCKING: Celebrities are using this one weird trick that doctors don't want you to know about! Click here to find out how you can lose 50 pounds in just 2 days!"],
    ["Local community comes together to rebuild park after storm damage. Volunteers spent the weekend planting trees and repairing playground equipment."]
]

# Custom CSS for newspaper theme
custom_css = """
body {
    background-color: #f8f5f0;
}

.gradio-container {
    font-family: 'Georgia', 'Times New Roman', serif !important;
}

#title {
    text-align: center;
    background: linear-gradient(135deg, #2c3e50 0%, #34495e 100%);
    color: #f8f5f0;
    padding: 30px;
    border-bottom: 4px solid #c0392b;
    font-family: 'Georgia', serif;
    text-transform: uppercase;
    letter-spacing: 2px;
    box-shadow: 0 4px 6px rgba(0,0,0,0.1);
}

#subtitle {
    text-align: center;
    color: #555;
    font-style: italic;
    padding: 15px;
    background: #fff;
    border-left: 3px solid #3498db;
    margin: 20px 0;
}

.input-text textarea {
    border: 2px solid #bdc3c7 !important;
    border-radius: 5px !important;
    font-family: 'Courier New', monospace !important;
}

footer {
    text-align: center;
    padding: 20px;
    color: #7f8c8d;
    font-size: 12px;
}
"""

# Create Gradio Interface
with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as ui:
    
    # Header
    gr.HTML("""
        <div id='title'>
            <h1 style='margin: 0; font-size: 48px; font-weight: bold;'>📰 THE TRUTH DETECTOR</h1>
            <p style='margin: 10px 0 0 0; font-size: 14px; letter-spacing: 3px;'>Powered by AI • Defending Truth Since 2024</p>
        </div>
    """)
    
    gr.HTML("""
        <div id='subtitle'>
            <p style='margin: 0; font-size: 16px;'>
                <strong>Verify news authenticity using advanced machine learning</strong><br/>
                Paste any news article below and let our AI-powered system analyze its credibility
            </p>
        </div>
    """)
    
    with gr.Row():
        with gr.Column(scale=2):
            input_text = gr.Textbox(
                lines=15,
                placeholder="📝 Paste your news article here...\n\nTip: Longer articles provide more accurate results.",
                label="NEWS ARTICLE TO VERIFY",
                elem_classes="input-text"
            )
            
            with gr.Row():
                submit_btn = gr.Button("🔍 ANALYZE ARTICLE", variant="primary", size="lg")
                clear_btn = gr.Button("🗑️ Clear", size="lg")
        
        with gr.Column(scale=1):
            gr.HTML("""
                <div style='background: #ecf0f1; padding: 20px; border-radius: 10px; border-left: 4px solid #3498db;'>
                    <h3 style='margin-top: 0; color: #2c3e50;'>ℹ️ How It Works</h3>
                    <ol style='color: #555; line-height: 1.8;'>
                        <li>Paste or type news text</li>
                        <li>AI analyzes content patterns</li>
                        <li>Get instant credibility score</li>
                        <li>Review detailed analysis</li>
                    </ol>
                    <hr style='border: 1px solid #bdc3c7;'/>
                    <p style='font-size: 12px; color: #7f8c8d; margin: 10px 0;'>
                        <strong>Accuracy:</strong> This model uses LSTM neural networks trained on thousands of verified articles.
                    </p>
                </div>
            """)
    
    # Results section
    gr.HTML("<hr style='margin: 30px 0; border: 2px solid #e0e0e0;'/>")
    
    with gr.Row():
        with gr.Column(scale=2):
            result_output = gr.HTML(label="Verdict")
        with gr.Column(scale=1):
            analysis_output = gr.Markdown(label="Statistics")
    
    # Confidence meter
    confidence_meter = gr.Slider(
        minimum=0,
        maximum=1,
        label="📊 Authenticity Score (0 = Fake, 1 = Real)",
        interactive=False,
        elem_id="confidence"
    )
    
    # Examples section
    gr.HTML("""
        <div style='margin-top: 30px; padding: 20px; background: #fff; border-radius: 10px; border: 2px solid #e0e0e0;'>
            <h3 style='color: #2c3e50; margin-top: 0;'>📋 Try These Examples</h3>
            <p style='color: #7f8c8d;'>Click on any example below to test the detector:</p>
        </div>
    """)
    
    gr.Examples(
        examples=examples,
        inputs=input_text,
        label="Sample Articles"
    )
    
    # Footer
    gr.HTML("""
        <footer>
            <p>⚠️ <strong>Disclaimer:</strong> This tool provides AI-based analysis and should not be the sole factor in determining news credibility. Always verify information from multiple trusted sources.</p>
            <p style='margin-top: 10px;'>Built with ❤️ using TensorFlow & Gradio | © 2024 Truth Detector Project</p>
        </footer>
    """)
    
    # Event handlers
    submit_btn.click(
        fn=predict_news,
        inputs=input_text,
        outputs=[result_output, analysis_output, confidence_meter]
    )
    
    clear_btn.click(
        fn=lambda: ("", "", "", 0),
        inputs=None,
        outputs=[input_text, result_output, analysis_output, confidence_meter]
    )

# Launch
ui.launch(share=True)