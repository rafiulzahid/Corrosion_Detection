# Corrosion Detection App

A **PyTorch** and **Gradio** web application for surface corrosion segmentation and severity classification. It segments corroded regions using a **U-Net + MobileNetV2 + CBAM** architecture and classifies images by corroded surface area percentage.

---

## Features

- **Model Selection:** Switch between `CBAM + IDAL (beta=0.90)` and `CBAM + DiceCE` checkpoints directly in the web interface.
- **Segmentation & Overlay:** Highlights detected corrosion in red over the uploaded image and reports the corroded area percentage.
- **Adjustable Thresholds:**
  - **Pixel threshold:** Controls pixel-wise prediction sensitivity (`0.10` – `0.90`).
  - **Minimum corroded area (%):** Sets the area cutoff (`0.1%` – `20.0%`) required to label an image as **Corrosion**.
- **Local, LAN & Live Public Link Access:** Open locally, across devices on your local network, or on other Wi-Fi and mobile networks via a Gradio live link.

---

## Repository Contents

- `app.py` — Gradio web interface, checkpoint loading, and inference runner.
- `predict.py` — Model loading, preprocessing, segmentation, and red-overlay generation.
- `requirements.txt` — Required Python dependencies.
- `.gitignore` — Excludes virtual environments, cache files, and `.pth` weight files from Git.
- `README.md` — Setup, usage, and network-sharing guide.

---

## Full Setup Instructions

### 1. Clone the Repository
Clone `https://github.com/rafiulzahid/Corrosion_Detection.git` and enter the `Corrosion_Detection` folder.

### 2. Create and Activate a Virtual Environment
Create a virtual environment named `.venv` using `python3 -m venv .venv`, then activate it (`source .venv/bin/activate` on Linux/macOS, or `.venv\Scripts\Activate.ps1` on Windows PowerShell). If your Linux system reports an externally managed environment or missing `venv` module, install `python3-venv` and `python3-full` first.

### 3. Install Dependencies
Upgrade `pip` inside `.venv` and install all packages listed in `requirements.txt`.

### 4. Add Trained Model Checkpoints Locally
Because `.pth` weight files are ignored by Git, create a `Model` folder in the project root and place your trained checkpoints inside it (`cbam_idal_beta0.90_best.pth` and `cbam_dicece_best.pth`). If your weights live in another folder, set the `CORROSION_CKPT_DIR` environment variable to that directory path before starting the app.

---

## Running & Opening Across Networks

Activate `.venv` and run `app.py`. Once launched, the terminal shows how to open the app in different network setups:

1. **Same Computer:** Open the local URL shown in the terminal (default port `7860` on `localhost`).
2. **Same Wi-Fi or Local Network (LAN):** Check your host machine's local IP address (for example, `192.168.1.x`) and open `http://<YOUR_LOCAL_IP>:7860` from any phone, tablet, or laptop connected to the same Wi-Fi or router. On Linux, allow TCP port `7860` in your firewall if external LAN devices cannot connect.
3. **Any Other Wi-Fi or Mobile Network (Live Public Link):** With Gradio public sharing enabled (`share=True`), the terminal prints a public `*.gradio.live` link. Click or share that link so anyone on another Wi-Fi network or mobile data can open the app while your server is running.

---

## Important Notes

- **Host machine must stay running:** Inference runs locally on your machine. Closing the terminal, sleeping the computer, or losing internet stops active sessions.
- **Temporary live URLs:** Gradio `*.gradio.live` links are temporary and expire automatically, generating a new URL on restart.
- **Network restrictions:** Some restricted office, school, or public networks may block outbound tunneling or custom ports. For always-on access without keeping your PC running, deploy the repository to a cloud host such as **Hugging Face Spaces**.
