from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# -----------------------------
# Load model + tokenizer + maxlen
# -----------------------------
model = load_model("nextword_model.h5")

with open("tokenizer.pkl", "rb") as f:
    token = pickle.load(f)

with open("maxlen.pkl", "rb") as f:
    Mlen = pickle.load(f)

word_index = token.word_index
index_word = {v:k for k,v in word_index.items()}

app = Flask(__name__)

# --------------------------------
# Next-word prediction function
# --------------------------------
def predict_next_word(seed_text, top_k):
    token_list = token.texts_to_sequences([seed_text])
    token_list = pad_sequences(token_list, maxlen=Mlen-1, padding="pre")

    preds = model.predict(token_list)[0]
    top_indices = preds.argsort()[-top_k:][::-1]
    return [index_word[i] for i in top_indices]

# -----------------------------
# Routes
# -----------------------------
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    seed = data["seed"]
    topk = int(data["topk"])

    predictions = predict_next_word(seed, topk)
    return jsonify({"predictions": predictions})

if __name__ == "__main__":
    app.run(debug=True)
