# MockMate AI 🎙️⚡

Your local AI mock-interview bestie that actually calls out your camera composure *and* grades your spoken answers—zero fake fluff, zero cloud lock-in if you run Ollama locally.

---

## ✨ What It Actually Does (No Cap)

- **Resume-Aware Question Drops (`/upload-resume`):** Toss in your PDF resume and get tailored technical questions generated via local **Ollama (`mistral`)** or cloud **Gemini**, with resilient local fallbacks so your flow never breaks.
- **Live Composure & Emotion Tracking:** Runs **ResEmoteNet** (7 facial expressions) + **MediaPipe** face landmarks to catch gaze drift, composure stability, and screen presence in real time.
- **Spoken Answer Coaching & Scoring:** Grades your interview transcripts per question (`70% Q&A + 20% Completion + 10% Emotion`), serves concrete improvements, and exports clean **ReportLab PDF** scorecards (`/finish-test`, `/dashboard`).
- **Dark Ocean Slate UI:** Redesigned local studio built for long prep sessions without eye strain.

## 🛠️ Stack Under the Hood

| Layer | Tech |
|---|---|
| Backend | Flask + SQLAlchemy / SQLite |
| Computer Vision | OpenCV, MediaPipe Face Landmarker, PyTorch (`ResEmoteNet`) |
| LLM / Speech | Ollama (`mistral`), Google Gemini API (optional), SpeechRecognition |
| Reports & UI | ReportLab PDFs, Jinja2, Custom Slate/Teal Design System |

## 🚀 Spin It Up Locally

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure environment secrets (never commit `.env`):**
   ```bash
   copy .env.example .env
   ```
   Fill in optional `GEMINI_API_KEY`, `SECRET_KEY`, and OAuth credentials only if needed. For 100% local Q&A generation, make sure Ollama (`ollama serve` + `ollama pull mistral`) is running.
3. **Launch the studio:**
   ```bash
   python src/app.py
   ```
   Open `http://127.0.0.1:5050` and start prepping.

## 🔒 Security Hygiene

- `.env`, SQLite `*.db`, `uploads/`, `sessions/`, and heavy `*.pth` weights are all excluded in `.gitignore`.
- `SECRET_KEY` reads from `.env` with a cryptographically random `os.urandom(32)` fallback—zero hardcoded keys in source.
