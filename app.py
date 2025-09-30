# app.py
import gradio as gr
import joblib
import numpy as np
from pathlib import Path

MODEL_PATH = Path("models/sk_tfidf_lr.joblib")

# Lazy loading: only load model file on first prediction to avoid crash if file is missing
_pipe = None
def get_pipe():
    global _pipe
    if _pipe is None:
        if not MODEL_PATH.exists():
            return None
        _pipe = joblib.load(MODEL_PATH)
    return _pipe

def predict(text: str):
    pipe = get_pipe()
    if pipe is None:
        return {"positive": 0.0, "negative": 0.0}, "Model file not found: models/sk_tfidf_lr.joblib. Please run python train.py first."

    text = (text or "").strip()
    if not text:
        return {"positive": 0.0, "negative": 0.0}, "Please enter text."

    # 1) Use the entire pipeline for prediction (automatically does TF-IDF -> LR)
    y = pipe.predict([text])[0]

    # 2) Get probability (if classifier supports predict_proba)
    if hasattr(pipe, "predict_proba"):
        p = pipe.predict_proba([text])[0]   # Note: call pipe, not clf
        score_neg, score_pos = float(p[0]), float(p[1])
    else:
        # 3) Otherwise use decision_function to approximate probability, also call pipe
        df = float(pipe.decision_function([text])[0])
        prob = 1 / (1 + np.exp(-df))
        score_pos, score_neg = float(prob), float(1 - prob)

    label = "positive" if y == 1 else "negative"
    msg = f"Predicted: {label}"
    return {"positive": score_pos, "negative": score_neg}, msg



with gr.Blocks(
    title="IMDb Sentiment Classifier",
    css="""
    .gradio-container {width: 700px !important; margin: auto;}
    .btn-row {display: flex; justify-content: flex-end; gap: 8px; margin-top: 8px;}
    #predict-btn, #clear-btn {width: 90px;}
    #predict-btn {background: #b3e5fc; color: #005b8f; border: none;}
    #predict-btn, #clear-btn {width: 90px;}
    #predict-btn {background: #b3e5fc; color: #005b8f; border: none;}
    #predict-btn:disabled {background: #e0e0e0; color: #888;}
    #clear-btn {background: #4caf50; color: #fff; border: none;}
    #clear-btn:disabled {background: #e0e0e0; color: #888;}
    """
) as demo:
    gr.Markdown("# IMDb Sentiment Classifier\nEnter an English movie review to see if it is positive or negative.")
    inp = gr.Textbox(label="Review (English)", lines=4, placeholder="I loved the movie...")
    with gr.Row(elem_classes=["btn-row"]):
        clear_btn = gr.Button("Clear", interactive=False, elem_id="clear-btn")
        btn = gr.Button("Predict", interactive=False, elem_id="predict-btn")
    out_dist = gr.Label(num_top_classes=2, label="Probability Distribution")
    out_txt = gr.Textbox(label="Result", interactive=False)

    def enable_btn(text):
        return gr.update(interactive=bool(text.strip()))
    def enable_btns(text):
        enable = bool(text.strip())
        return [gr.update(interactive=enable), gr.update(interactive=enable)]

    inp.input(enable_btns, inp, [btn, clear_btn])
    btn.click(predict, inp, [out_dist, out_txt])
    def clear_all():
        return "", gr.update(interactive=False), gr.update(interactive=False), {"positive": 0.0, "negative": 0.0}, ""
    clear_btn.click(clear_all, None, [inp, btn, clear_btn, out_dist, out_txt])

if __name__ == "__main__":
    print("Launching Gradio app...")
    demo.launch()
