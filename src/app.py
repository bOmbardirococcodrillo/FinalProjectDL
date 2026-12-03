import json
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

EXPORT = Path(__file__).resolve().parent.parent / "export"
MODEL_PATH = EXPORT / "model.onnx"          # пізніше можна замінити на model_int8.onnx
labels = json.loads((EXPORT / "labels.json").read_text(encoding="utf-8"))
CLASSES = labels["classes"]
SIZE = labels["image_size"]
THRESHOLD = labels.get("threshold") or 0.5  # тимчасово 0.5, поки немає порогу з валідації

session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name


def preprocess(img: Image.Image) -> np.ndarray:
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize((SIZE, SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0   # 0..1, нормалізація вже всередині моделі
    return x.transpose(2, 0, 1)[None]               # [1,3,S,S]


def predict(img):
    if img is None:
        return {}, "Upload a photo first."
    probs = session.run(None, {input_name: preprocess(img)})[0][0]
    top3 = np.argsort(probs)[::-1][:3]
    result = {CLASSES[i]: float(probs[i]) for i in top3}
    best = probs[top3[0]]
    if best < THRESHOLD:
        msg = f"I'm unsure (confidence {best:.0%} is below {THRESHOLD:.0%}). Try a clearer photo."
    else:
        msg = f"Most likely: {CLASSES[top3[0]]} ({best:.0%})"
    return result, msg


with gr.Blocks(title="Smart Waste-Sorting Assistant") as demo:
    gr.Markdown(
        "# Smart Waste-Sorting Assistant\n"
        "Upload a photo of one waste item and the app suggests which bin it belongs in.\n\n"
        "**Note:** this is a student project. The model can be wrong, so check "
        "your local recycling rules when in doubt."
    )
    with gr.Row():
        inp = gr.Image(type="pil", label="Photo of the item")
        with gr.Column():
            out_label = gr.Label(num_top_classes=3, label="Top 3 predictions")
            out_msg = gr.Textbox(label="Result", interactive=False)
    gr.Button("Classify").click(predict, inp, [out_label, out_msg])

if __name__ == "__main__":
    demo.launch()