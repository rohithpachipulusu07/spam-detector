from pathlib import Path
import joblib
import gradio as gr

MODEL_PATH = Path(__file__).with_name("spam_detector_model.joblib")


def load_model():
    artifact = joblib.load(MODEL_PATH)
    return artifact["vectorizer"], artifact["model"]


vectorizer, model = load_model()


def predict_spam(message: str) -> str:
    if not message or not str(message).strip():
        return "Please enter a message to classify."

    transformed = vectorizer.transform([message])
    prediction = model.predict(transformed)[0]
    return "Spam" if prediction == 1 else "Ham"


iface = gr.Interface(
    fn=predict_spam,
    inputs=gr.Textbox(
        lines=4,
        placeholder="Type a message here...",
        label="Message",
    ),
    outputs=gr.Textbox(label="Prediction"),
    title="Message Spam Detector",
    description="Enter a message and the model will classify it as spam or ham.",
    examples=[
        ["Congratulations! You have won a free prize. Call now!"],
        ["Hey, are we still meeting later?"],
        ["Free entry in a weekly prize draw!"],
    ],
)


if __name__ == "__main__":
    iface.launch(share=False, server_name="0.0.0.0", server_port=7860)
