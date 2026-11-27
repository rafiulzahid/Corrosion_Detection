import os
import gradio as gr
from predict import load_model, classify

CKPT_DIR = os.environ.get("CORROSION_CKPT_DIR", "/home/rafiul/Corrosion/Model")

CANDIDATES = {
    "CBAM + IDAL (beta=0.90)": "cbam_idal_beta0.90_best.pth",
    "CBAM + DiceCE": "cbam_dicece_best.pth",
}


def load_available_models(ckpt_dir: str, candidates: dict[str, str]) -> dict:
    loaded = {}
    missing = []
    failed = []

    for label, filename in candidates.items():
        ckpt_path = os.path.join(ckpt_dir, filename)
        if not os.path.isfile(ckpt_path):
            missing.append(ckpt_path)
            continue
        try:
            loaded[label] = load_model(ckpt_path)
        except Exception as exc:
            failed.append(f"{filename} ({exc})")

    if missing:
        print(f"[Warning] Missing checkpoint files: {', '.join(missing)}")
    if failed:
        print(f"[Warning] Failed to load checkpoints: {'; '.join(failed)}")

    return loaded


MODELS = load_available_models(CKPT_DIR, CANDIDATES)
MODEL_NAMES = list(MODELS.keys())
DEFAULT_MODEL = MODEL_NAMES[0] if MODEL_NAMES else None


def run(image, model_name, pixel_thresh, area_thresh_pct):
    if image is None:
        raise gr.Error("Please upload an image.")
    if not MODELS or not model_name or model_name not in MODELS:
        raise gr.Error(
            f"No valid model loaded. Place your .pth checkpoint(s) in '{CKPT_DIR}' and restart the app."
        )

    model = MODELS[model_name]
    area_thresh = float(area_thresh_pct) / 100.0
    pixel_thresh = float(pixel_thresh)

    try:
        label, ratio, _mask, overlay = classify(
            model, image, pixel_thresh, area_thresh
        )
    except Exception as exc:
        raise gr.Error(f"Inference failed: {exc}") from exc

    return label, f"{float(ratio) * 100:.2f}%", overlay


with gr.Blocks(title="Corrosion Detection") as demo:
    gr.Markdown(
        "# Corrosion Detection\n"
        "Segments corrosion with a U-Net / MobileNetV2 / CBAM model and classifies "
        "the image using the corroded-area percentage."
    )

    if not MODEL_NAMES:
        gr.Markdown(
            f"**No checkpoints found in `{CKPT_DIR}`.** Add at least one `.pth` file "
            f"(`{', '.join(CANDIDATES.values())}`) and restart `app.py`."
        )

    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="numpy", label="Upload image")
            model_dropdown = gr.Dropdown(
                choices=MODEL_NAMES,
                value=DEFAULT_MODEL,
                label="Model",
                interactive=bool(MODEL_NAMES),
            )
            pixel_slider = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.5,
                step=0.05,
                label="Pixel threshold P(corrosion)",
            )
            area_slider = gr.Slider(
                minimum=0.1,
                maximum=20.0,
                value=1.0,
                step=0.1,
                label="Min. corroded area (%) to label 'Corrosion'",
            )
            submit_btn = gr.Button("Detect Corrosion", variant="primary")

        with gr.Column():
            result_box = gr.Textbox(label="Result", interactive=False)
            area_box = gr.Textbox(label="Corroded area", interactive=False)
            overlay_out = gr.Image(label="Corrosion overlay (red)", interactive=False)

    submit_btn.click(
        fn=run,
        inputs=[image_input, model_dropdown, pixel_slider, area_slider],
        outputs=[result_box, area_box, overlay_out],
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",  # Allows access from other devices on your Wi-Fi / LAN
        server_port=7860,       # Fixed port for easy local network access
        share=True,             # Creates a public *.gradio.live link anyone can click
        inbrowser=True,         # Automatically opens the app in your browser on launch
    )