# MockMate AI 🎙️⚡

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Studio-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResEmoteNet-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-0D9488?style=for-the-badge)](https://ollama.com/)

Your local AI mock-interview bestie that actually calls out your camera composure *and* grades your spoken answers—zero fake fluff, zero cloud lock-in if you run Ollama locally.

---

## ✨ What It Actually Does (No Cap)

- **Resume-Aware Question Drops (`/upload-resume`):** Drop a PDF resume and get tailored technical questions powered by local **Ollama (`mistral`)** or optional **Google Gemini**, backed by resilient local fallbacks so prep never stalls.
- **Live Composure & Emotion Tracking:** Runs **ResEmoteNet** (7 facial expressions) + **MediaPipe** face landmarks to score composure stability and screen presence in real time.
- **Spoken Answer Coaching & Scoring:** Grades spoken responses per question (`70% Q&A + 20% Completion + 10% Emotion`), serves concrete improvements, and exports **ReportLab PDF** scorecards (`/finish-test`, `/dashboard`).
- **Dark Ocean Slate UI:** Focused desktop/mobile layout built for marathon prep without eye strain.

## 📁 Repository Layout

```text
MockMate-AI/
├── src/                  # Flask app, resume parser, MediaPipe + ResEmoteNet pipeline
├── templates/            # Dark Ocean Slate HTML views (landing, interview, dashboard, auth)
├── static/               # CSS tokens, UI modules, icons & assets
├── models/               # Model checkpoints directory (large .pth weights gitignored)
├── docs/                 # Setup & tuning references
├── requirements.txt
└── .env.example
```

## 🛠️ Stack Under the Hood

| Layer | Tech |
|---|---|
| Web Backend | Flask, SQLAlchemy / SQLite, Werkzeug (`scrypt`/`pbkdf2` password hashes) |
| Computer Vision | OpenCV, MediaPipe Face Landmarker, PyTorch (`ResEmoteNet`) |
| LLM & Speech | Ollama (`mistral`), Google Gemini API (optional), SpeechRecognition |
| Reporting & UI | ReportLab PDFs, Jinja2, Custom Slate/Teal Design System |

## 🚀 Spin It Up Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure environment secrets (never commit `.env`):**
   ```bash
   copy .env.example .env
   ```
   Optionally add `GEMINI_API_KEY` / `SECRET_KEY`. For 100% offline question generation, start Ollama (`ollama serve` + `ollama pull mistral`).
3. **Launch the studio:**
   ```bash
   python src/app.py
   ```
   Open `http://127.0.0.1:5050` in Chrome.

## 🔒 Security & Privacy

- `.env`, SQLite `*.db`, `uploads/`, `sessions/`, and large `*.pth` weights are blocked via `.gitignore`.
- `app.secret_key` reads `SECRET_KEY` from `.env` with a cryptographically random `os.urandom(32)` fallback.
