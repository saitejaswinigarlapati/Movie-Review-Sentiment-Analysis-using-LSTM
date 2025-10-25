import gradio as gr
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle

# Load the model (Keras 3 .keras format)
model = tf.keras.models.load_model("movie_review_sentiment_lstm_model.keras")

with open("movie_review_sentiment_lstm_tokenizer.pkl", "rb") as handle:
    tokenizer = pickle.load(handle)

max_length = 200  # same as in training

# Prediction function
def predict_sentiment(review):
    seq = tokenizer.texts_to_sequences([review])
    padded = pad_sequences(seq, maxlen=max_length, padding='post', truncating='post')
    prediction = model.predict(padded)[0][0]
    sentiment = "😊 Positive" if prediction > 0.5 else "😞 Negative"
    return {sentiment: float(prediction) if prediction > 0.5 else 1 - float(prediction)}

# Gradio UI
demo = gr.Interface(
    fn=predict_sentiment,
    inputs=gr.Textbox(label="Enter a movie review"),
    outputs=gr.Label(label="Sentiment Prediction"),
    title="🎬 Movie Review Sentiment Analysis (LSTM)",
    description="Enter a movie review to see if the model classifies it as positive or negative.",
    examples=[
        ["Absolutely loved the movie! It was amazing!"],
        ["The plot was boring and predictable."]
    ]
)

demo.launch(share=True)


