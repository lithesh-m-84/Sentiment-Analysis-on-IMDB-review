from flask import Flask, render_template, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

app = Flask(__name__)

# Load trained model and tokenizer
model = load_model("sentiment_lstm_tokenized.h5")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

maxlen = 200

def encode_text(text):
    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=maxlen)
    return padded

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    text = data.get('review', '')
    if not text.strip():
        return jsonify({'error': 'Empty review'}), 400

    encoded = encode_text(text)
    prediction = float(model.predict(encoded, verbose=0)[0][0])
    sentiment = 'Positive' if prediction > 0.5 else 'Negative'
    return jsonify({'sentiment': sentiment})

if __name__ == "__main__":
    app.run(debug=True)
