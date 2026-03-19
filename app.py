from flask import Flask, render_template, request, jsonify
import pickle
import nltk
import os
import logging
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords

# ── Logging ────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── NLTK Downloads ──────────────────────────────────────────────────────
nltk.download('punkt',     quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

app = Flask(__name__)

# ── Load Model (absolute path so it always works) ───────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH      = os.path.join(BASE_DIR, 'model.pkl')
VECTORIZER_PATH = os.path.join(BASE_DIR, 'vectorizer.pkl')

try:
    model      = pickle.load(open(MODEL_PATH,      'rb'))
    vectorizer = pickle.load(open(VECTORIZER_PATH, 'rb'))
    logger.info("✅ Model and Vectorizer loaded successfully.")
except FileNotFoundError as e:
    logger.error(f"❌ File not found: {e}")
    model = vectorizer = None
except Exception as e:
    logger.error(f"❌ Load error: {e}")
    model = vectorizer = None

ps         = PorterStemmer()
stop_words = set(stopwords.words('english'))


def transform_text(text: str) -> str:
    text  = str(text).lower()
    words = nltk.word_tokenize(text)
    return " ".join(
        ps.stem(w) for w in words
        if w.isalnum() and w not in stop_words
    )


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    message = request.form.get('message', '').strip()

    if not message:
        return render_template('index.html', error="⚠️ Please enter a message.")

    if len(message) < 5:
        return render_template('index.html', error="⚠️ Message is too short.")

    if model is None or vectorizer is None:
        return render_template('index.html',
            error="❌ Model not found. Place model.pkl and vectorizer.pkl next to app.py")

    try:
        transformed  = transform_text(message)
        vector_input = vectorizer.transform([transformed])
        result       = model.predict(vector_input)[0]

        confidence = None
        if hasattr(model, 'predict_proba'):
            proba      = model.predict_proba(vector_input)[0]
            confidence = round(max(proba) * 100, 2)

        prediction_type = "spam" if result == 1 else "ham"
        prediction      = "SPAM ❌" if result == 1 else "NOT SPAM ✅"

        logger.info(f"Prediction: {prediction} | Confidence: {confidence}%")

        return render_template('index.html',
            prediction=prediction,
            prediction_type=prediction_type,
            confidence=confidence,
            original_message=message)

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return render_template('index.html', error=f"❌ Error: {str(e)}")


@app.route('/health')
def health():
    return jsonify({
        "status"            : "ok",
        "model_loaded"      : model is not None,
        "vectorizer_loaded" : vectorizer is not None,
    })


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug, host="0.0.0.0", port=5000)