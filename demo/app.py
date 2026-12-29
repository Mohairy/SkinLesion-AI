"""The demo website. It runs only on this computer.

python -m demo.app          then open http://127.0.0.1:5000
"""
import argparse
import io
import json
import os
import threading
import webbrowser

from flask import Flask, abort, jsonify, render_template, request, send_file
from PIL import Image

from demo.build_files import OUTPUT_PATH

RUNS = "experiments/runs"
PHOTOS = "data/processed/images"
MODELS = [
    ("DermLIP, zero-shot", "dermlip_e1"), ("DermLIP, linear probe", "dermlip_e2"),
    ("PanDerm, linear probe", "panderm_e1"), ("PanDerm, MLP probe", "panderm_e2"),
    ("Swin-T, frozen", "swin_e1"), ("Swin-T, fine-tuned", "swin_e2"),
    ("EfficientNet-B0, frozen", "efficientnet_e1"), ("EfficientNet-B0, fine-tuned", "efficientnet_e2"),
    ("MobileViT-S, frozen", "mobilevit_e1"), ("MobileViT-S, fine-tuned", "mobilevit_e2"),
    ("LGGC-Net, full", "lggcnet_e1"), ("LGGC-Net, no graph attention", "lggcnet_e2"),
]
# Photos from the final test sets. The files are not on GitHub, so the page hides them if they are missing.
EXAMPLES = json.load(open("demo/examples.json", encoding="utf-8"))

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB
Image.MAX_IMAGE_PIXELS = 60_000_000
predictor = None
one_at_a_time = threading.Lock()


def get_results():
    rows = []
    for name, run in MODELS:
        row = {"name": name}
        for split in ["test", "external"]:
            with open(f"{RUNS}/{run}_seed42/metrics_{split}.json", encoding="utf-8") as file:
                metrics = json.load(file)
            row[split] = metrics["macro_f1"]
            row[split + "_recall"] = metrics["malignant_recall"]
        rows.append(row)
    return sorted(rows, key=lambda row: -row["external"])


@app.get("/")
def home():
    examples = [dict(e, number=i) for i, e in enumerate(EXAMPLES) if os.path.exists(f"{PHOTOS}/{e['file']}")]
    return render_template("index.html", examples=examples, results=get_results())


@app.get("/example/<int:number>")
def example(number):
    if number >= len(EXAMPLES):
        abort(404)
    path = os.path.abspath(f"{PHOTOS}/{EXAMPLES[number]['file']}")
    if not os.path.exists(path):
        abort(404)
    return send_file(path)


@app.post("/predict")
def predict():
    file = request.files.get("photo")
    if file is None:
        return jsonify(error="Please choose a photo first."), 400
    try:
        image = Image.open(io.BytesIO(file.read()))
        image.load()
    except Exception:  # Pillow has many different errors for bad files
        return jsonify(error="This file could not be opened as a photo. Try a JPG or PNG."), 400
    if min(image.size) < 64:
        return jsonify(error="This photo is too small. Use one that is at least 64 pixels wide and high."), 400
    try:
        with one_at_a_time:
            return jsonify(predictor.predict(image))
    except ValueError as error:
        return jsonify(error=str(error)), 400


@app.errorhandler(413)
def too_big(error):
    return jsonify(error="This file is bigger than 20 MB. Try a smaller one."), 413


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-browser", action="store_true")
    arguments = parser.parse_args()

    if not os.path.exists(OUTPUT_PATH):
        raise SystemExit(OUTPUT_PATH + " is missing. Run: python -m demo.build_files")
    print("Loading the model, please wait...", flush=True)
    from demo.predictor import Predictor
    predictor = Predictor()
    address = f"http://127.0.0.1:{arguments.port}"
    print(f"Ready. Open {address}   (press Ctrl+C to stop)", flush=True)
    if not arguments.no_browser:
        threading.Timer(1, webbrowser.open, [address]).start()
    app.run(host="127.0.0.1", port=arguments.port)
