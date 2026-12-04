# ==================== Clean Terminal Setup ====================
import os
import sys

# Add local libs to sys.path to avoid system/user site-package conflicts
# This ensures we load the compatible versions we just installed in ./libs
libs_path = os.path.join(os.path.dirname(__file__), 'libs')
if os.path.exists(libs_path) and libs_path not in sys.path:
    sys.path.insert(0, libs_path)

import warnings

# Suppress TensorFlow/oneDNN logs completely
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # 0=all, 1=info, 2=warning, 3=error
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Suppress Fortran Ctrl-C abort message (forrtl: error (200))
os.environ['FOR_DISABLE_CONSOLE_CTRL_HANDLER'] = '1'

# Suppress all Python warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=DeprecationWarning)
warnings.filterwarnings('ignore', module='google.generativeai')

# ==================== Imports ====================

import time
import uuid
import json
import logging
import cv2
import numpy as np
import textwrap
import markdown
from flask import (
    Flask, render_template, request, redirect,
    url_for, session, jsonify, flash, make_response, send_file, Response
)
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from datetime import datetime
from pypdf import PdfReader
import google.generativeai as genai
import ast
from dotenv import load_dotenv
import re
import requests

# Load environment variables from .env file (one level up)
env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env')
load_dotenv(env_path)

# Configure Gemini API
if os.getenv("GOOGLE_API_KEY"):
    genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
else:
    print("⚠️ WARNING: GOOGLE_API_KEY not found in environment variables. AI features will fail.")
# ============================
# IMPORTS
# ============================
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import base64
from io import BytesIO
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak, Image as ReportLabImage
from reportlab.graphics.shapes import Drawing, Rect, Circle, String, Group, Line
from reportlab.pdfgen import canvas
from authlib.integrations.flask_client import OAuth


# ============================
# CONFIGURATION
# ============================
SESSIONS_FOLDER = os.path.join(os.path.dirname(__file__), '..', 'sessions')
os.makedirs(SESSIONS_FOLDER, exist_ok=True)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================
# 1. Squeeze-and-Excitation Block
# ============================
class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


# ============================
# 2. Residual Block
# ============================
class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


# ============================
# 3. ResEmoteNet Model (same as training)
# ============================
class ResEmoteNet(nn.Module):
    def __init__(self, num_classes=7):
        super(ResEmoteNet, self).__init__()

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        self.se = SEBlock(256)

        self.res_block1 = ResidualBlock(256, 512, stride=2)
        self.res_block2 = ResidualBlock(512, 1024, stride=2)
        self.res_block3 = ResidualBlock(1024, 2048, stride=2)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(2048, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 256)
        self.fc4 = nn.Linear(256, num_classes)

        self.dropout1 = nn.Dropout(0.3)
        self.dropout2 = nn.Dropout(0.4)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)

        x = F.relu(self.bn2(self.conv2(x)))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.max_pool2d(x, 2)

        x = self.se(x)

        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.res_block3(x)

        x = self.pool(x)
        x = torch.flatten(x, 1)

        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        x = F.relu(self.fc3(x))
        x = self.dropout2(x)
        x = self.fc4(x)
        return x


# ============================
# 4. Load Model Weights
# ============================
# Only load model in the actual worker process, not the reloader
if os.environ.get('WERKZEUG_RUN_MAIN') == 'true':
    model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "best_resemotenet_model.pth")

    model = ResEmoteNet(num_classes=7).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    print("✔ Model loaded correctly!")


# ============================
# 5. Transforms (same as test_transforms)
# ============================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ============================
# 6. Emotion Labels (mapped to 3 emotions: Happy, Neutral, Nervous)
# ============================
# Original fine-grained model indices:
# 0: Happy, 1: Surprise, 2: Sad, 3: Anger, 4: Disgust, 5: Fear, 6: Neutral
# Map them to 3 emotions:
# Happy group: Happy (0), Surprise (1) -> Positive
# Neutral group: Neutral (6) -> Normal
# Nervous group: Sad (2), Anger (3), Disgust (4), Fear (5) -> Negative/Nervous

fine_to_coarse = {
    0: "Happy",     # Happy
    1: "Happy",     # Surprise -> Happy
    2: "Nervous",   # Sad -> Nervous
    3: "Nervous",   # Anger -> Nervous
    4: "Nervous",   # Disgust -> Nervous
    5: "Nervous",   # Fear -> Nervous
    6: "Neutral"    # Neutral
}


# ============================
# 7. Prediction Function
# ============================
def predict_emotion(img_path):
    img = Image.open(img_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        prob = torch.softmax(output, dim=1)
        pred_idx = torch.argmax(prob, dim=1).item()

    # print("DEBUG PRED:", pred_idx, "->", fine_to_coarse.get(pred_idx))


    # DEBUG: Print all raw probabilities
    # 0:Happy, 1:Surprise, 2:Sad, 3:Anger, 4:Disgust, 5:Fear, 6:Neutral
    # raw_probs = {i: prob[0][i].item() for i in range(7)}
    # print(f"RAW: {[f'{v:.2f}' for v in raw_probs.values()]}")

    # ---------------------------------------------------------
    # NEW EMOTION MAPPING (Simplified to 2 Categories)
    # ---------------------------------------------------------
    # Happy: ONLY pure happiness (class 0)
    # Nervous: EVERYTHING ELSE (Surprise, Sad, Anger, Disgust, Fear, Neutral)
    
    p = prob[0]
    
    # ---------------------------------------------------------
    # STRICT BINARY MAPPING: HAPPY vs NERVOUS
    # ---------------------------------------------------------
    # Happy (0) -> Happy
    # ALL OTHERS (1-6) -> Nervous
    # This explicitly includes Neutral (6) mapping to Nervous
    
    happy_score = p[0].item()
    nervous_score = p[1].item() + p[2].item() + p[3].item() + p[4].item() + p[5].item() + p[6].item()
    
    scores = {
        "Happy": happy_score,
        "Nervous": nervous_score
    }
    
    # ---------------------------------------------------------
    # BIAS ADJUSTMENT
    # ---------------------------------------------------------
    # Boost Happy slightly to detect genuine smiles
    # Nervous captures everything else (resting face, stress, etc.)
    
    scores["Happy"] *= 1.4      # Boost genuine smiles
    scores["Nervous"] *= 0.6    # Reduce aggregation bias
    
    best_emotion = max(scores, key=scores.get)
    confidence = scores[best_emotion]
    
    # FINAL SAFETY CHECK: Ensure ONLY Happy or Nervous
    if best_emotion not in ["Happy", "Nervous"]:
        best_emotion = "Nervous"  # Default fallback

    # Green text output without emojis - DISABLED to prevent terminal spam
    # print(f"\033[92m[MODEL] Prediction: {best_emotion} (Conf: {confidence:.2f})\033[0m")
    
    return best_emotion, confidence


# ============================
# Emotion Weights and Smoothing
# ============================
EMOTION_WEIGHT = {
    "Happy": 1.0,      # Positive emotion: +score
    "Neutral": 0.65,   # Normal emotion: steady score
    "Nervous": 0.2     # Negative emotion: -score (Sad, Fear, Anger, Disgust combined)
}

# Emotion smoothing to reduce flickering
emotion_history = {}  # Store recent emotions per session for smoothing

def smooth_emotion_prediction(session_id, current_emotion, confidence, window_size=3):
    """
    Smooth emotion predictions over the last N frames to reduce flickering.
    Returns the smoothed emotion and updated history.
    """
    if session_id not in emotion_history:
        emotion_history[session_id] = []
    
    # Add prediction regardless of confidence (we want to see nervous)
    emotion_history[session_id].append(current_emotion)
    
    # Keep only last N predictions
    recent = emotion_history[session_id][-window_size:]
    
    if not recent:
        return current_emotion
    
    # Use majority voting on recent predictions
    smoothed = max(set(recent), key=recent.count)
    
    # Debug logging
    if session_id in emotion_history and len(emotion_history[session_id]) % 5 == 0:
        print(f"🔍 Smoothing Debug - Session: {session_id[:20]}...")
        print(f"   Current: {current_emotion} ({confidence:.2%})")
        print(f"   Recent 3: {recent}")
        print(f"   Smoothed: {smoothed}")
    
    return smoothed

# ============================
# Face Detection (Multiple faces detection)
# ============================
# ==================== MediaPipe Initialization (Tasks API) ====================
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Suppress MediaPipe/TensorFlow C++ logging
os.environ['GLOG_minloglevel'] = '2'  # 0=all, 1=info, 2=warning, 3=error

# Suppress Abseil logging (used by MediaPipe)
import absl.logging
absl.logging.set_verbosity(absl.logging.FATAL)

MEDIAPIPE_AVAILABLE = True
face_landmarker = None

# Context manager to suppress C++ stderr output
class SuppressStderr:
    def __enter__(self):
        self._original_stderr = os.dup(sys.stderr.fileno())
        self._devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self._devnull, sys.stderr.fileno())

    def __exit__(self, exc_type, exc_val, exc_tb):
        os.dup2(self._original_stderr, sys.stderr.fileno())
        os.close(self._devnull)
        os.close(self._original_stderr)

# Only load model in the actual worker process, not the reloader
if os.environ.get('WERKZEUG_RUN_MAIN') == 'true':
    try:
        # Model path: src/models/face_landmarker.task
        model_path = os.path.join(os.path.dirname(__file__), 'models', 'face_landmarker.task')
        
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=5,
            min_face_detection_confidence=0.5)
        
        # Suppress C++ warnings during initialization
        with SuppressStderr():
            face_landmarker = vision.FaceLandmarker.create_from_options(options)
            
        print("✔ MediaPipe FaceLandmarker loaded successfully.")
        
    except Exception as e:
        print(f"⚠️ MediaPipe initialization failed: {e}. Emotion detection will be limited.")
        MEDIAPIPE_AVAILABLE = False
else:
    # In reloader process, we don't need the model
    pass


def analyze_face_properties(image_np):
    """
    Analyze face using MediaPipe Face Landmarker (Tasks API).
    Returns:
       num_faces (int)
       is_smiling (bool)
       is_neutral_geom (bool)
       face_detected (bool)
    """
    if not MEDIAPIPE_AVAILABLE or face_landmarker is None:
        return 1, False, True, True

    try:
        # Convert numpy array (Assumed RGB from previous context) to MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_np)
        
        # Detect faces
        detection_result = face_landmarker.detect(mp_image)
        
        if not detection_result.face_landmarks:
            return 0, False, False, False

        num_faces = len(detection_result.face_landmarks)
        
        # Check first face for smile
        # detection_result.face_landmarks is a list of lists of NormalizedLandmark
        face_landmarks = detection_result.face_landmarks[0]
        h, w, _ = image_np.shape

        # Helper to get coords
        def get_pt(idx):
            lm = face_landmarks[idx]
            return np.array([lm.x * w, lm.y * h])

        # Landmarks
        # Left corner: 61, Right corner: 291
        # Upper lip bottom: 13, Lower lip top: 14
        # Left cheek: 234, Right cheek: 454
        
        left_corner = get_pt(61)
        right_corner = get_pt(291)
        upper_lip = get_pt(13)
        lower_lip = get_pt(14)
        left_cheek = get_pt(234)
        right_cheek = get_pt(454)

        # Dimensions
        mouth_width = np.linalg.norm(left_corner - right_corner)
        face_width = np.linalg.norm(left_cheek - right_cheek)
        mouth_open = np.linalg.norm(upper_lip - lower_lip)

        # Ratios
        width_ratio = mouth_width / (face_width + 1e-6)
        open_ratio = mouth_open / (mouth_width + 1e-6)

        # --- LIP CORNER UPLIFT (key for closed-mouth smile) ---
        # When smiling, the corners of the mouth rise above the mid-lip center.
        # mid_lip = midpoint between upper & lower lip landmarks (center of mouth vertically)
        mid_lip_y = (upper_lip[1] + lower_lip[1]) / 2.0
        left_corner_y  = left_corner[1]
        right_corner_y = right_corner[1]

        # In image coords Y increases downward, so corners ABOVE mid = lower Y value
        # uplift > 0 means corners are above the lip center (smiling)
        left_uplift  = mid_lip_y - left_corner_y
        right_uplift = mid_lip_y - right_corner_y
        avg_uplift   = (left_uplift + right_uplift) / 2.0

        # Normalise uplift against face height so it's scale-independent
        face_height  = image_np.shape[0]
        uplift_ratio = avg_uplift / (face_height + 1e-6)

        # --- SMILE & NEUTRAL HEURISTICS ---
        # Closed-mouth smile: lips stretched wide, corners lifted — open_ratio stays low
        is_stretching   = width_ratio > 0.35          # wider than neutral (was 0.38)
        is_corners_up   = uplift_ratio > 0.004         # corners visibly higher than lip centre
        is_teeth_shown  = (open_ratio > 0.05) and (width_ratio > 0.34)

        # A smile = (wide stretch OR corners lifted) — one is enough for closed-mouth smile
        is_smiling = (is_stretching and is_corners_up) or is_teeth_shown or \
                     (is_stretching and width_ratio > 0.40)  # very wide = smile even without lift

        print(f"[SMILE DBG] width={width_ratio:.3f} open={open_ratio:.3f} "
              f"uplift={uplift_ratio:.4f} => smiling={is_smiling}")

        # 2. Neutral: Not smiling, mouth closed/relaxed, normal width
        is_neutral_geom = (not is_smiling) and (width_ratio < 0.36) and (open_ratio < 0.15)

        return num_faces, is_smiling, is_neutral_geom, True
        
    except Exception as e:
        print(f"Face analysis error: {e}")
        return 1, False, False, True

# Legacy wrapper if needed, but we'll use analyze_face_properties mostly
def detect_faces_in_frame(image):
    n, _, detected = analyze_face_properties(image)
    return n, detected




# ==================== Pre-defined prompts ====================
PARSER_PROMPT = """
I want you to extract information from a PDF resume.
Summarize it into a JSON with EXACTLY the following structure
///
{"personal_detail":{"first_name":"","last_name":"","email":"","phone_number":"",
"location":"","portfolio_website_url":"","linkedin_url":"","github_main_page_url":""},
"education_history":[{"university":"","education_level":"","graduation_year":"",
"graduation_month":"","majors":"","GPA":""}],
"work_experience":[{"job_title":"","company":"","location":"","begin_time":"",
"end_time":"","job_summary":""}],
"project_experience":[{"project_name":"","project_description":""}]}
///
My original resume is as below:
"""


RESUME_BASED_QUESTIONS_PROMPT = """
You are MockMate AI, an expert technical interviewer conducting a technical interview.
Based on the candidate's resume, generate exactly 5 deep, technical questions about their:
- Projects they worked on
- Technologies they used
- Domain-specific expertise
- Work experience


Make questions specific to their resume content. Output JSON strictly as:
{
  "resume_questions": ["question1", "question2", "question3", "question4", "question5"]
}


Resume text:
{resume}
"""


FOLLOWUP_QUESTION_PROMPT = """
You are MockMate AI, an expert technical interviewer conducting a technical interview.


The candidate was asked: "{original_question}"


The candidate answered: "{candidate_answer}"


Based on the candidate's answer and the context of the original question, generate ONE insightful follow-up question that:
1. Probes deeper into their understanding of concepts mentioned in their answer
2. Asks about technical details or architectural decisions
3. Explores related technologies or methodologies they mentioned
4. Tests their practical knowledge about the topic


Make it sound natural and conversational, like a real interviewer would ask.


Output ONLY the follow-up question as plain text, no JSON, no formatting.
"""





# ==================== PDF text extraction ====================
def pdf_to_text(pdf_path):
    try:
        reader = PdfReader(pdf_path)
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return text
    except Exception as e:
        print(f"⚠️ PDF extraction error ({pdf_path}): {e}")
        return ""


# ==================== Gemini helpers ====================
_GEMINI_QUOTA_UNTIL = 0.0


def _call_ollama_fallback(prompt, temperature=0.3):
    """Quick local Ollama fallback using cached local models when Gemini is unavailable."""
    payload_base = {
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature},
    }
    lower_prompt = prompt.lower()
    if "no json" not in lower_prompt and (
        "output json" in lower_prompt
        or "valid json" in lower_prompt
        or "json object" in lower_prompt
        or "json with" in lower_prompt
    ):
        payload_base["format"] = "json"
    for model_tag in ("mistral", "llama3.1", "llama3.2:3b"):
        try:
            resp = requests.post(
                "http://127.0.0.1:11434/api/generate",
                json={"model": model_tag, **payload_base},
                timeout=(1.5, 60.0),
            )
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            text = (resp.json().get("response") or "").strip()
            if text:
                return text
        except Exception:
            break
    return ""


def call_gemini(prompt, model_name="gemini-2.0-flash", temperature=0.3):
    global _GEMINI_QUOTA_UNTIL
    now = time.time()
    if now < _GEMINI_QUOTA_UNTIL:
        ollama_text = _call_ollama_fallback(prompt, temperature=temperature)
        if ollama_text:
            return ollama_text
        raise RuntimeError("Gemini cooldown active and local Ollama returned empty response.")

    try:
        model = genai.GenerativeModel(model_name)
        response = model.generate_content(prompt, generation_config={"temperature": temperature})
        return (response.text or "").strip()
    except Exception as e:
        err_str = str(e)
        if "429" in err_str or "ResourceExhausted" in type(e).__name__ or "quota" in err_str.lower() or "credits" in err_str.lower():
            _GEMINI_QUOTA_UNTIL = now + 300.0
        print(f"⚠️ Gemini API unavailable ({type(e).__name__}: {e}). Trying local fallback...")
        ollama_text = _call_ollama_fallback(prompt, temperature=temperature)
        if ollama_text:
            return ollama_text
        raise


def extract_resume_json(resume_text):
    prompt = PARSER_PROMPT + "\n" + resume_text
    try:
        return call_gemini(prompt, temperature=0.0)
    except Exception:
        return "{}"

RESUME_ANALYZER_PROMPT = """
You are MockMate AI, an expert Career Coach, Resume Reviewer and ATS specialist.
I am providing you with the text extracted from a resume.
Please analyze it thoroughly and return EXACTLY a JSON object with the following structure.
Do NOT include any text outside the JSON. Output ONLY valid JSON.

{
  "overall_score": 85,
  "key_strengths": ["Clear project descriptions", "Strong academic background"],
  "areas_for_improvement": ["Lack of quantifiable metrics", "Formatting is inconsistent"],
  "suggested_keywords": ["Machine Learning", "Python", "Agile"],
  "improved_summary": "A highly motivated software engineer with...",

  "ats_score": 72,
  "ats_verdict": "Moderately ATS Friendly",
  "ats_issues": [
    "No clear section headers (Experience, Education, Skills)",
    "Uses tables or columns which parsers struggle with",
    "Missing LinkedIn URL or GitHub link"
  ],
  "ats_tips": [
    "Use a single-column layout",
    "Add standard section headers",
    "Include measurable achievements with numbers"
  ],

  "job_matches": [
    {"role": "Software Engineer", "match_percent": 88, "reason": "Strong Python and project experience"},
    {"role": "ML Engineer", "match_percent": 76, "reason": "ML projects and relevant coursework"},
    {"role": "Data Analyst", "match_percent": 65, "reason": "Data skills present but limited analytics tools"},
    {"role": "Backend Developer", "match_percent": 80, "reason": "API and database experience"},
    {"role": "Full Stack Developer", "match_percent": 70, "reason": "Frontend skills mentioned but limited"}
  ],

  "locations_to_apply": [
    {"city": "Bangalore", "reason": "India's top tech hub, highest demand for this profile"},
    {"city": "Hyderabad", "reason": "Strong MNC and startup ecosystem"},
    {"city": "Pune", "reason": "Growing tech sector, lower competition"},
    {"city": "Remote (Global)", "reason": "Profile suits remote-first companies"}
  ]
}

Resume text:
{resume}
"""

def analyze_resume_with_ollama(resume_text):
    """Analyze resume using local Ollama Mistral model. Independent of Gemini API."""
    prompt = RESUME_ANALYZER_PROMPT.replace("{resume}", resume_text)
    try:
        response = requests.post(
            'http://localhost:11434/api/generate',
            json={
                "model": "mistral",
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )
        response.raise_for_status()
        return response.json().get('response', '')
    except Exception as e:
        print(f"[Resume Analyzer] Ollama error: {e}")
        return ''


def generate_resume_based_questions(resume_text):
    prompt = RESUME_BASED_QUESTIONS_PROMPT.replace("{resume}", resume_text)
    try:
        return call_gemini(prompt, temperature=0.7)
    except Exception:
        return "{}"


def generate_followup_question(original_question, candidate_answer):
    """Generate a follow-up question based on the candidate's answer"""
    prompt = FOLLOWUP_QUESTION_PROMPT.replace("{original_question}", original_question)
    prompt = prompt.replace("{candidate_answer}", candidate_answer)
    try:
        response = call_gemini(prompt, temperature=0.7)
        cleaned = response.strip().strip('"\'')
        if cleaned.startswith('{'):
            parsed = safe_json_load(cleaned)
            cleaned = (parsed.get('question') or parsed.get('followup_question') or cleaned).strip()
        if cleaned:
            return cleaned
    except Exception as e:
        print(f"⚠️ Follow-up fallback used: {e}")
    return "Could you walk me through the specific trade-offs, edge cases, and testing steps you used there?"


# ==================== Safe JSON parsing ====================
def safe_json_load(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except:
                return {}
        return {}


# ==================== Initialize interview structure ====================
def initialize_interview_questions(resume_text):
    """
    Structure interview questions as:
    Q1-3: General intro
    Q4,6,8,10,12: Resume-based
    Q5,7,9,11,13: Follow-up (placeholder initially)
    Q14-15: Closing questions
    """
    general_intro_questions = [
        "Tell me about yourself and your professional background.",
        "What are your greatest strengths as a professional?",
        "Describe a challenging project you worked on recently."
    ]
    
    closing_questions = [
        "Where do you see yourself in 5 years?",
        "Why should we hire you for this position?"
    ]
    
    # Generate 5 resume-based questions
    resume_q_resp = generate_resume_based_questions(resume_text)
    resume_q_json = safe_json_load(resume_q_resp)
    resume_questions = [q for q in (resume_q_json.get("resume_questions", []) or []) if isinstance(q, str) and q.strip()]

    # Resume-aware topic fallbacks when external LLM credits/local daemon are unavailable
    topic_questions = [
        (("python", "flask", "fastapi", "django"), "You listed Python backend experience—how do you structure request validation, error handling, and database sessions cleanly in your APIs?"),
        (("react", "javascript", "typescript", "html", "css"), "Walk me through a frontend interface you built—how did you manage component state, loading states, and responsiveness?"),
        (("machine learning", "deep learning", "pytorch", "tensorflow", "scikit-learn", "xgboost"), "Describe an end-to-end machine learning project on your resume—how did you prevent data leakage and validate model performance?"),
        (("sql", "postgres", "mysql", "sqlite", "mongodb", "database"), "How did you design the schema and optimize slow queries in your database-backed projects?"),
        (("nlp", "llm", "gemini", "bert", "transformers", "langchain"), "Tell me about your work with language models or NLP—how did you evaluate output quality and handle latency or API failures?"),
        (("docker", "aws", "cloud", "git", "ci/cd", "linux"), "How have you packaged, versioned, and deployed your projects reliably across environments?"),
    ]
    lowered_resume = (resume_text or "").lower()
    for keywords, question in topic_questions:
        if len(resume_questions) >= 5:
            break
        if any(kw in lowered_resume for kw in keywords) and question not in resume_questions:
            resume_questions.append(question)

    # Ensure we have 5 questions
    fallback_questions = [
        "Tell me about a technical challenge you faced in your projects.",
        "What technologies are you most comfortable working with?",
        "Describe your development process from start to finish.",
        "How do you stay updated with new technologies?",
        "What's your approach to debugging complex issues?"
    ]
    for fb_q in fallback_questions:
        if len(resume_questions) >= 5:
            break
        if fb_q not in resume_questions:
            resume_questions.append(fb_q)
    
    questions = []
    # Q1-3: General intro
    questions.extend(general_intro_questions)
    
    # Q4-13: Resume-based + follow-ups
    for q in resume_questions:
        questions.append(q)
        questions.append("__FOLLOWUP__")
    
    # Q14-15: Closing
    questions.extend(closing_questions)
    
    return questions



def generate_questions_from_resume(resume_path, resume_text=None):
    """Generate initial question structure"""
    if resume_text is None:
        resume_text = pdf_to_text(resume_path)
    
    return initialize_interview_questions(resume_text)


# -------------------------------------------------------------------
# Flask configuration
# -------------------------------------------------------------------
base_dir = os.path.dirname(os.path.dirname(__file__))
app = Flask(__name__, 
            template_folder=os.path.join(base_dir, 'templates'),
            static_folder=os.path.join(base_dir, 'static'),
            instance_path=os.path.join(base_dir, 'instance'))
app.jinja_env.add_extension('jinja2.ext.do')
app.secret_key = os.getenv('SECRET_KEY', os.urandom(32))
app.config['UPLOAD_FOLDER'] = os.path.join(base_dir, 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL', 'sqlite:///users.db')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# OAuth Configuration
oauth = OAuth(app)

# Register Google
oauth.register(
    name='google',
    server_metadata_url='https://accounts.google.com/.well-known/openid-configuration',
    client_kwargs={'scope': 'openid email profile'}
)

# Register GitHub
oauth.register(
    name='github',
    client_kwargs={'scope': 'user:email'},
    api_base_url='https://api.github.com/',
    access_token_url='https://github.com/login/oauth/access_token',
    authorize_url='https://github.com/login/oauth/authorize',
)

db = SQLAlchemy(app)
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ============================
# RATE LIMITING (Flask-Limiter)
# Protects AI endpoints from hammering
# ============================
try:
    from flask_limiter import Limiter
    from flask_limiter.util import get_remote_address
    limiter = Limiter(
        get_remote_address,
        app=app,
        default_limits=["200 per minute"],
        storage_uri="memory://"
    )
    LIMITER_AVAILABLE = True
    print("✔ Rate limiter initialized.")
except ImportError:
    LIMITER_AVAILABLE = False
    class _DummyLimiter:
        """No-op limiter when flask_limiter is not installed."""
        def limit(self, *a, **kw):
            def decorator(f): return f
            return decorator
        def exempt(self, f): return f
    limiter = _DummyLimiter()
    print("⚠️  flask-limiter not installed – rate limiting disabled. Run: pip install flask-limiter")

class InterviewSession(db.Model):
    __tablename__ = "interview_sessions"
    id = db.Column(db.Integer, primary_key=True)
    session_key = db.Column(db.String(200), unique=True, nullable=False)  # e.g. userId_timestamp
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    resume_path = db.Column(db.String(500))
    resume_text = db.Column(db.Text)
    start_time = db.Column(db.DateTime, default=datetime.now)
    end_time = db.Column(db.DateTime)
    status = db.Column(db.String(50), default="running")
    overall_score = db.Column(db.Float)
    warnings = db.Column(db.Integer, default=0)

    answers = db.relationship("Answer", backref="session", cascade="all, delete-orphan")
    expressions = db.relationship("Expression", backref="session", cascade="all, delete-orphan")



class Answer(db.Model):
    __tablename__ = "answers"
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey("interview_sessions.id"), nullable=False)
    question_index = db.Column(db.Integer, nullable=False)
    question_text = db.Column(db.Text)
    answer_text = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.now)
    score = db.Column(db.Float)         # 0-100
    evaluation_comment = db.Column(db.Text)
    suggested_improved_answer = db.Column(db.Text)



class Expression(db.Model):
    __tablename__ = "expressions"
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey("interview_sessions.id"), nullable=False)
    emotion = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    timestamp = db.Column(db.DateTime, default=datetime.now)



# -------------------------------------------------------------------
# Database model
# -------------------------------------------------------------------
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=True) # password optional for OAuth
    oauth_provider = db.Column(db.String(50)) # google, github
    oauth_id = db.Column(db.String(100))
    created_at = db.Column(db.DateTime, default=datetime.now)

class ChatMessage(db.Model):
    __tablename__ = "chat_messages"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("user.id"), nullable=False)
    role = db.Column(db.String(50), nullable=False) # 'user' or 'assistant'
    content = db.Column(db.Text, nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.now)

def compute_emotion_score(expression_list):
    """
    expression_list: list of {'emotion': str, 'confidence': float}
    Returns emotion score (0 to 100)
    
    Happy: 100
    Neutral: 80 (Stable/Professional)
    Nervous: 40 (Needs improvement)
    """
    if not expression_list:
        return 0.0
    
    total_score = 0.0
    total_count = 0
    
    for e in expression_list:
        emo = e.get('emotion', 'Neutral')
        # We value consistency.
        if emo == 'Happy':
            total_score += 100
        elif emo == 'Neutral':
            total_score += 80  # Good professional baseline
        else:
            # Nervous/Negative
            total_score += 40
        
        total_count += 1
    
    if total_count == 0:
        return 0.0
    
    return round(total_score / total_count, 1)


def calculate_mock_score(ts):
    """
    ts: in‑memory test session dict from test_sessions[s_id]

    Returns:
      {
        'overall_score', 'answered_questions', 'total_questions',
        'warnings', 'warning_breakdown', 'feedback', 'tips',
        'emotion_score', 'qa_average', 'duration'
      }
    """
    answers = ts.get('answers', [])
    questions = ts.get('questions', [])
    warnings = ts.get('warnings', 0)

    # -------- answered / total ----------
    # Filter out empty answers
    valid_answers = [a for a in answers if a and (isinstance(a, dict) and a.get('text') or isinstance(a, str) and a.strip())]
    answered = len(valid_answers)
    total = len([q for q in questions if q != "__FOLLOWUP__"])
    
    # Calculate Completion Rate (0-100)
    completion_rate = (answered / total * 100) if total > 0 else 0

    # -------- QA average (use per‑question scores if present) ----------
    per_q_scores = []
    for a in answers:
        if isinstance(a, dict) and a.get('score') is not None:
             per_q_scores.append(a.get('score'))
    
    if per_q_scores:
        qa_avg = sum(per_q_scores) / len(per_q_scores)
    else:
        qa_avg = 0.0

    # -------- Emotion score (0-100) ----------
    emotion_score = compute_emotion_score(ts.get('expression_data', []))

    # -------- Calculate Overall Score ----------
    # Formula:
    # 1. Completion Rate: 20%
    # 2. QA Quality: 70% (Most important)
    # 3. Emotion: 10%
    
    weighted_score = (completion_rate * 0.2) + (qa_avg * 0.7) + (emotion_score * 0.1)
    
    # -------- Warnings penalty: 3 free, then -1 each ----------
    penalty = max(0, (warnings - 3) * 1)
    
    final = max(0, min(100, weighted_score - penalty))

    # -------- Warning breakdown ----------
    warning_breakdown = {}
    for warning in ts.get('warning_details', []):
        w_type = warning['type']
        warning_breakdown[w_type] = warning_breakdown.get(w_type, 0) + 1

    # -------- Duration (start_time → end_time or now) ----------
    start_str = ts.get('start_time')
    end_str = ts.get('end_time')
    try:
        start_dt = datetime.fromisoformat(start_str) if start_str else None
    except Exception:
        start_dt = None
    try:
        end_dt = datetime.fromisoformat(end_str) if end_str else datetime.now()
    except Exception:
        end_dt = datetime.now()

    if start_dt:
        delta = end_dt - start_dt
        secs = int(delta.total_seconds())
        mins, s = divmod(secs, 60)
        duration_str = f"{mins}m {s}s"
    else:
        duration_str = "N/A"

    return {
        'overall_score': round(final, 1),
        'answered_questions': answered,
        'total_questions': total,
        'warnings': warnings,
        'warning_penalty': penalty, # Added for UI display
        'warning_breakdown': warning_breakdown,
        'feedback': generate_mock_feedback(final),
        'tips': generate_tips_from_warnings(warning_breakdown),
        'emotion_score': emotion_score,
        'qa_average': round(qa_avg, 1),
        'duration': duration_str,
    }




def evaluate_answer_with_gemini(question, candidate_answer, model_name="gemini-2.0-flash"):
    """
    Returns a dict: {'score': float(0-100), 'comment': str, 'improved_answer': str}
    The prompt instructs Gemini to output strict JSON
    """
    eval_prompt = f"""
You are MockMate AI, an expert technical interviewer and evaluator.
Given the question and a candidate's answer, return a JSON object exactly like:
{{"score": <number 0-100>, "comment":"<brief evaluation>", "improved_answer":"<a concise better answer that the candidate could have said>"}}


Question: {question}
Candidate Answer: {candidate_answer}


Score should reflect correctness, depth, clarity, and relevance.
Keep JSON compact and valid.
"""
    try:
        raw = call_gemini(eval_prompt, model_name=model_name, temperature=0.0)
        parsed = safe_json_load(raw)
        # ensure defaults
        return {
            'score': float(parsed.get('score', 0)),
            'comment': parsed.get('comment', '').strip(),
            'improved_answer': parsed.get('improved_answer', '').strip()
        }
    except Exception as e:
        print("Error evaluating with Gemini:", e)
        words = [w for w in (candidate_answer or "").strip().split() if w]
        word_count = len(words)
        if word_count == 0:
            return {'score': 0.0, 'comment': 'No answer provided.', 'improved_answer': ''}
        heuristic_score = min(82.0, max(35.0, 28.0 + word_count * 1.1))
        return {
            'score': round(heuristic_score, 1),
            'comment': 'Local fallback evaluation (Gemini quota depleted): answer covers key context; add concrete metrics and edge-case trade-offs for stronger technical depth.',
            'improved_answer': 'Lead with the problem scope, quantify your impact (latency, accuracy, or throughput), and close with one architectural trade-off you validated.'
        }



# -------------------------------------------------------------------
# In-memory store for test sessions
# -------------------------------------------------------------------
test_sessions = {}
ALLOWED_EXTENSIONS = {'pdf', 'doc', 'docx'}



def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# -------------------------------------------------------------------
# Session Export Function
# -------------------------------------------------------------------
# Export function moved to end of file to support new folder structure



def export_session_to_json(ts, session_key, user_id):
    """
    Export interview session data to a JSON file in the sessions folder
    """
    try:
        # Create user-specific folder
        user_folder = os.path.join(SESSIONS_FOLDER, f"user_{user_id}")
        os.makedirs(user_folder, exist_ok=True)
        
        # Prepare session data
        session_data = {
            'session_key': session_key,
            'user_id': user_id,
            'start_time': ts.get('start_time'),
            'end_time': ts.get('end_time'),
            'status': ts.get('status', 'running'),
            'resume_path': ts.get('resume_path'),
            'warnings': ts.get('warnings', 0),
            'warning_details': ts.get('warning_details', []),
            'overall_score': ts.get('overall_score'),
            'questions_and_answers': [],
            'emotion_analysis': ts.get('expression_data', [])
        }
        
        # Add Q&A pairs
        questions = ts.get('questions', [])
        answers = ts.get('answers', [])
        
        for i, question in enumerate(questions):
            if question == "__FOLLOWUP__":
                continue
            answer_data = answers[i] if i < len(answers) else None
            session_data['questions_and_answers'].append({
                'question_number': i + 1,
                'question': question,
                'answer': answer_data.get('text') if answer_data else '',
                'timestamp': answer_data.get('timestamp') if answer_data else '',
                'score': answer_data.get('score') if answer_data else None,
                'evaluation': answer_data.get('evaluation') if answer_data else None
            })
        
        # Save to JSON file in session specific folder
        session_folder = os.path.join(user_folder, session_key)
        os.makedirs(session_folder, exist_ok=True)
        
        filename = f"{session_key}.json"
        filepath = os.path.join(session_folder, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(session_data, f, indent=2, ensure_ascii=False)
        
        print(f"✅ Session exported to: {filepath}")
        return filepath
    except Exception as e:
        print(f"❌ Error exporting session: {e}")
        return None



# -------------------------------------------------------------------
# Context Processor - Add previous_sessions to all templates
# -------------------------------------------------------------------
@app.context_processor
def inject_previous_sessions():
    context_data = {
        'previous_sessions': [],
        'user_avatar_url': None
    }
    
    if 'user_id' in session:
        user_id = session['user_id']
        
        # 1. Previous Sessions
        sessions = InterviewSession.query.filter_by(user_id=user_id).order_by(InterviewSession.start_time.desc()).limit(5).all()
        for s in sessions:
            context_data['previous_sessions'].append({
                'id': s.id,
                'session_key': s.session_key,
                'start_time': s.start_time if s.start_time else None,
                'score': round(s.overall_score) if s.overall_score else 'N/A'
            })
            
        # 2. Avatar URL logic
        avatar_filename = f"uploads/avatars/user_{user_id}.png"
        avatar_path = os.path.join(app.static_folder, 'uploads', 'avatars', f'user_{user_id}.png')
        
        if os.path.exists(avatar_path):
            context_data['user_avatar_url'] = url_for('static', filename=avatar_filename)
        else:
            seed = session.get('user_name', 'User')
            context_data['user_avatar_url'] = None
            
    return context_data

# -------------------------------------------------------------------
# Auth Routes (OAuth)
# -------------------------------------------------------------------
@app.route('/login/google')
def login_google():
    redirect_uri = url_for('auth_google', _external=True)
    return oauth.google.authorize_redirect(redirect_uri)

@app.route('/auth/google')
def auth_google():
    token = oauth.google.authorize_access_token()
    user_info = token.get('userinfo')
    if not user_info: # Fallback
        user_info = oauth.google.get('https://www.googleapis.com/oauth2/v3/userinfo').json()
        
    email = user_info.get('email')
    name = user_info.get('name')
    google_id = user_info.get('sub')
    
    # Check if user exists
    user = User.query.filter_by(email=email).first()
    if not user:
        # Create new user
        user = User(name=name, email=email, oauth_provider='google', oauth_id=google_id)
        db.session.add(user)
        db.session.commit()
    
    session['user_id'] = user.id
    session['user_name'] = user.name
    session['user_email'] = user.email
    return redirect(url_for('test_setup')) # Changed from dashboard to test_setup

@app.route('/login/github')
def login_github():
    redirect_uri = url_for('auth_github', _external=True)
    return oauth.github.authorize_redirect(redirect_uri)

@app.route('/auth/github')
def auth_github():
    token = oauth.github.authorize_access_token()
    resp = oauth.github.get('user')
    profile = resp.json()
    
    # Get email (might be private)
    email = profile.get('email')
    if not email:
        emails_resp = oauth.github.get('user/emails')
        emails = emails_resp.json()
        for e in emails:
            if e.get('primary') and e.get('verified'):
                email = e.get('email')
                break
    
    name = profile.get('name') or profile.get('login')
    github_id = str(profile.get('id'))
    
    user = User.query.filter_by(email=email).first()
    if not user:
        user = User(name=name, email=email, oauth_provider='github', oauth_id=github_id)
        db.session.add(user)
        db.session.commit()
        
    session['user_id'] = user.id
    session['user_name'] = user.name
    session['user_email'] = user.email
    return redirect(url_for('test_setup')) # Changed from dashboard to test_setup

# -------------------------------------------------------------------
# Auth Routes (Traditional)
# -------------------------------------------------------------------
@app.route('/')
def home():
    # Note: previous_sessions is now globally available from context processor
    return render_template('home.html')


@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form['name'].strip()
        email = request.form['email'].strip().lower()
        password = request.form['password']

        if User.query.filter_by(email=email).first():
            flash('Email already exists!', 'error')
        else:
            hashed = generate_password_hash(password)
            db.session.add(User(name=name, email=email, password=hashed))
            db.session.commit()
            flash('Account created successfully!', 'success')
            return redirect(url_for('login'))
    return render_template('signup.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email'].strip().lower()
        password = request.form['password']

        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            session['user_id'] = user.id
            session['user_name'] = user.name
            session['user_email'] = user.email
            flash('Login successful!', 'success')
            return redirect(url_for('test_setup'))
        else:
            flash('Invalid email or password!', 'error')
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out!', 'info')
    return redirect(url_for('home'))


@app.route('/test-setup')
def test_setup():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('test_setup.html')


@app.route('/upload-resume', methods=['POST'])
def upload_resume():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    if 'resume' not in request.files or request.files['resume'].filename == '':
        flash('No file selected!', 'error')
        return redirect(url_for('test_setup'))

    file = request.files['resume']
    if allowed_file(file.filename):
        # Use a consistent filename: user_id + original filename
        # This prevents duplicate uploads of the same resume
        file_extension = os.path.splitext(secure_filename(file.filename))[1]
        unique_filename = f"{session['user_id']}_resume{file_extension}"
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)

        resume_text = pdf_to_text(filepath)

        # Generate a longer, unique session ID using UUID
        session_id = f"{session['user_id']}_SID_{uuid.uuid4().hex[:16].upper()}"
        # create persistent DB session
        db_session = InterviewSession(
            session_key=session_id,
            user_id=session['user_id'],
            resume_path=filepath,
            resume_text=resume_text,
            start_time=datetime.now()
        )
        db.session.add(db_session)
        db.session.commit()

        # keep in-memory for realtime interaction
        test_sessions[session_id] = {
            'db_id': db_session.id,
            'user_id': session['user_id'],
            'resume_path': filepath,
            'resume_text': resume_text,
            'questions': generate_questions_from_resume(filepath, resume_text),
            'current_question': 0,
            'question_start_time': datetime.now(),  # Initialize grace period
            'answers': [],
            'start_time': datetime.now().isoformat(),
            'warnings': 0,
            'warning_details': [],
            'warnings': 0,
            'warning_details': [],
            'expression_data': [],
            'last_warning_time': None  # Initialize cooldown tracker
        }
        session['test_session_id'] = session_id
        flash('Resume uploaded successfully!', 'success')
        return redirect(url_for('interview'))
    else:
        flash('Invalid file type! Upload PDF, DOC, or DOCX.', 'error')
        return redirect(url_for('test_setup'))


@app.route('/save-session-data', methods=['POST'])
def save_session_data():
    """
    InSession button: Save current session data to database
    This allows saving progress even if the interview hasn't ended yet
    """
    if 'user_id' not in session or 'test_session_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401

    s_id = session['test_session_id']
    user_id = session['user_id']
    
    if s_id not in test_sessions:
        return jsonify({'error': 'Invalid session'}), 400

    ts = test_sessions[s_id]
    
    print(f"\n💾 SAVE SESSION DATA CALLED (InSession)")
    print(f"   Session ID: {s_id}")
    print(f"   User ID: {user_id}")
    
    try:
        # Save all current data to database
        db_id = ts.get('db_id')
        
        if not db_id:
            return jsonify({'error': 'No database session'}), 400
        
        db_session = InterviewSession.query.get(db_id)
        if not db_session:
            return jsonify({'error': 'Session not found in database'}), 400
        
        # Save answers
        answers = ts.get('answers', [])
        questions = ts.get('questions', [])
        
        answers_saved = 0
        for i, answer_data in enumerate(answers):
            if answer_data and answer_data.get('text'):
                existing = Answer.query.filter_by(
                    session_id=db_id, 
                    question_index=i
                ).first()
                
                if not existing:
                    question_text = questions[i] if i < len(questions) else ""
                    ans_row = Answer(
                        session_id=db_id,
                        question_index=i,
                        question_text=question_text,
                        answer_text=answer_data.get('text', ''),
                        timestamp=datetime.now(),
                        score=answer_data.get('score'),
                        evaluation_comment=answer_data.get('evaluation', {}).get('comment', ''),
                        suggested_improved_answer=answer_data.get('evaluation', {}).get('improved_answer', '')
                    )
                    db.session.add(ans_row)
                    answers_saved += 1
        
        # Save expressions
        expressions = ts.get('expression_data', [])
        existing_expr_count = Expression.query.filter_by(session_id=db_id).count()
        
        expr_saved = 0
        if len(expressions) > existing_expr_count:
            for expr in expressions[existing_expr_count:]:
                try:
                    expr_row = Expression(
                        session_id=db_id,
                        emotion=expr.get('emotion'),
                        confidence=expr.get('confidence'),
                        timestamp=datetime.fromisoformat(expr.get('timestamp', datetime.now().isoformat()))
                    )
                    db.session.add(expr_row)
                    expr_saved += 1
                except Exception as e:
                    print(f"⚠️ Error saving expression: {e}")
        
        db.session.commit()
        
        print(f"✅ Session data saved!")
        print(f"   - Answers saved: {answers_saved}")
        print(f"   - Expressions saved: {expr_saved}")
        
        return jsonify({
            'success': True,
            'message': 'Session data saved successfully',
            'answers_saved': answers_saved,
            'expressions_saved': expr_saved
        })
        
    except Exception as e:
        print(f"❌ Error saving session data: {e}")
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@app.route('/interview')
def interview():
    if 'user_id' not in session or 'test_session_id' not in session:
        return redirect(url_for('login'))
    s_id = session['test_session_id']
    if s_id not in test_sessions:
        return redirect(url_for('test_setup'))
    return render_template('interview.html', test_session=test_sessions[s_id], session_key=s_id)


@app.route('/submit-answer', methods=['POST'])
def submit_answer():
    if 'user_id' not in session or 'test_session_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401

    s_id = session['test_session_id']
    if s_id not in test_sessions:
        return jsonify({'error': 'Invalid session'}), 400

    data = request.json
    answer = data.get('answer', '') or ''
    q_index = data.get('question_index', 0)

    ts = test_sessions[s_id]
    questions = ts.get('questions', [])

    if len(ts['answers']) <= q_index:
        ts['answers'].extend([None] * (q_index - len(ts['answers']) + 1))
    ts['answers'][q_index] = {'text': answer, 'timestamp': datetime.now().isoformat()}

    print(f"\n📝 Answer saved for Q{q_index + 1}: {answer[:50]}...")

    # [REMOVED] Dummy emotion generation - We only want real data now as per user request.

    follow_up_generated = False
    if q_index < len(questions) and "__FOLLOWUP__" not in questions[q_index]:
        original_question = questions[q_index]
        try:
            follow_up_question = generate_followup_question(original_question, answer)
            print(f"🤖 AI-generated Follow-up: {follow_up_question}")

            for i in range(q_index + 1, len(questions)):
                if questions[i] == "__FOLLOWUP__":
                    ts['questions'][i] = follow_up_question
                    follow_up_generated = True
                    print(f"✅ Follow-up stored at position {i + 1}")
                    break
        except Exception as e:
            print(f"⚠️ Error generating follow-up: {e}")

    # ---------- Evaluation & scoring ----------
    try:
        print(f"\n🔍 EVALUATING Q{q_index + 1}:")
        print(f"   Question: {questions[q_index][:80]}...")
        print(f"   Answer length: {len(answer)} chars")
        
        if not answer.strip():
            # No answer provided
            eval_result = {
                'score': 0.0,
                'comment': 'No answer provided.',
                'improved_answer': ''
            }
            print(f"   ⚠️ No answer provided - score: 0")
        else:
            print(f"   🤖 Calling Gemini API for evaluation...")
            eval_result = evaluate_answer_with_gemini(questions[q_index], answer)

            # Simple heuristic to avoid 50% for very weak answers
            raw_score = float(eval_result.get('score', 0.0))
            length = len(answer.split())
            if length < 5:
                raw_score = min(raw_score, 30)   # one-liners
            elif length < 15:
                raw_score = min(raw_score, 60)   # short answers

            eval_result['score'] = max(0.0, min(100.0, raw_score))
            print(f"   ✅ Evaluation complete - score: {eval_result['score']}")

        # persist to DB if we have db_id
        db_id = ts.get('db_id')
        if db_id:
            db_session = InterviewSession.query.get(ts['db_id'])
            if db_session:
                ans_row = Answer(
                    session_id=db_session.id,
                    question_index=q_index,
                    question_text=questions[q_index],
                    answer_text=answer,
                    timestamp=datetime.utcnow(),
                    score=eval_result['score'],
                    evaluation_comment=eval_result['comment'],
                    suggested_improved_answer=eval_result['improved_answer']
                )
                db.session.add(ans_row)
                db.session.commit()

        # store evaluation in in-memory structure
        ts['answers'][q_index].update({
            'score': eval_result['score'],
            'evaluation': {
                'comment': eval_result['comment'],
                'improved_answer': eval_result['improved_answer']
            }
        })
        print(f"✅ Evaluation saved for Q{q_index + 1}:")
        print(f"   Score: {eval_result['score']}")
        print(f"   Answer object: {ts['answers'][q_index]}")
    except Exception as e:
        print("❌ Evaluation error:", e)
        import traceback
        traceback.print_exc()

    return jsonify({
        'success': True,
        'message': 'Answer saved successfully',
        'follow_up_generated': follow_up_generated
    })



@app.route('/next-question', methods=['POST'])
def next_question():
    s_id = session.get('test_session_id')
    if not s_id or s_id not in test_sessions:
        return jsonify({'error': 'Not authenticated'}), 401
    
    ts = test_sessions[s_id]
    current_idx = ts['current_question']

    next_idx = current_idx + 1
    if next_idx >= len(ts['questions']):
        return jsonify({'error': 'No more questions'}), 400

    if ts['questions'][next_idx] == "__FOLLOWUP__":
        prev_answer_data = ts['answers'][current_idx] if current_idx < len(ts['answers']) else None
        prev_answer = prev_answer_data.get('text') if prev_answer_data else ""
        prev_question = ts['questions'][current_idx]

        if prev_answer:
            followup = generate_followup_question(prev_question, prev_answer)
        else:
            followup = "Could you elaborate more on your previous answer?"
        
        ts['questions'][next_idx] = followup
        print(f"🔄 Generated follow-up on-the-fly for position {next_idx + 1}")

    ts['current_question'] = next_idx
    ts['question_start_time'] = datetime.now()  # Start grace period timer
    print(f"➡️ Moving to question {next_idx + 1}: {ts['questions'][next_idx][:50]}...")
    
    return jsonify({
        'current_question': next_idx,
        'question': ts['questions'][next_idx]
    })



@app.route('/prev-question', methods=['POST'])
def prev_question():
    s_id = session.get('test_session_id')
    if not s_id or s_id not in test_sessions:
        return jsonify({'error': 'Not authenticated'}), 401
    ts = test_sessions[s_id]
    prev_idx = max(ts['current_question'] - 1, 0)
    ts['current_question'] = prev_idx
    
    print(f"⬅️ Moving back to question {prev_idx + 1}")
    
    return jsonify({
        'current_question': prev_idx,
        'question': ts['questions'][prev_idx]
    })


@app.route('/add-warning', methods=['POST'])
def add_warning():
    s_id = session.get('test_session_id')
    if not s_id or s_id not in test_sessions:
        return jsonify({'error': 'Not authenticated'}), 401
    
    ts = test_sessions[s_id]
    ts['warnings'] += 1
    
    data = request.json
    w_type = data.get('type', 'general')
    
    # Store warning details
    warning_detail = {
        'type': w_type,
        'timestamp': datetime.now().isoformat(),
        'question_number': ts['current_question'] + 1
    }
    
    if 'warning_details' not in ts:
        ts['warning_details'] = []
    ts['warning_details'].append(warning_detail)
    
    print(f"⚠️ Warning #{ts['warnings']}: {w_type} at Q{warning_detail['question_number']}")
    
    return jsonify({
        'warnings': ts['warnings'],
        'message': f'Warning: {w_type.title()} detected!'
    })


@app.route('/start-session', methods=['POST'])
def start_session():
    """Explicitly start the session timer and emotion recording"""
    s_id = session.get('test_session_id')
    if not s_id or s_id not in test_sessions:
        return jsonify({'error': 'Not authenticated'}), 401
    
    ts = test_sessions[s_id]
    
    # Only start if not already started to preserve original start time if called multiple times
    if not ts.get('started'):
        ts['started'] = True
        ts['start_time'] = datetime.now().isoformat()
        # Clear any pre-session expressions that might have slipped in
        ts['expression_data'] = []
        print(f"🎬 SESSION STARTED EXPLICITLY: {s_id}")
    else:
        print(f"ℹ️ Session already started: {s_id}")
        
    return jsonify({'success': True, 'start_time': ts['start_time']})


@app.route('/save-emotion', methods=['POST'])
def save_emotion():
    """Save emotion/expression data from camera during interview"""
    s_id = session.get('test_session_id')
    if not s_id or s_id not in test_sessions:
        return jsonify({'error': 'Not authenticated'}), 401
    
    ts = test_sessions[s_id]
    
    # STRICT GATE: Only save if session has started
    if not ts.get('started'):
        return jsonify({'success': False, 'message': 'Session not started'})

    data = request.json
    
    emotion = data.get('emotion', 'Neutral')
    confidence = float(data.get('confidence', 0.0))
    
    if 'expression_data' not in ts:
        ts['expression_data'] = []
    
    ts['expression_data'].append({
        'emotion': emotion,
        'confidence': confidence,
        'timestamp': datetime.now().isoformat()
    })
    
    return jsonify({'success': True, 'total_expressions': len(ts['expression_data'])})


def save_session_to_database(ts, s_id, user_id):
    """
    Save all session data (answers, expressions) to the database.
    Called when session ends (either normally or prematurely).
    """
    db_id = ts.get('db_id')
    
    if not db_id:
        print(f"⚠️ No db_id in test session")
        return False
    
    try:
        db_session = InterviewSession.query.get(db_id)
        if not db_session:
            print(f"❌ Session not found in DB: {db_id}")
            return False
        
        print(f"💾 Saving session to database: {db_session.session_key}")
        
        # Update session metadata
        db_session.end_time = datetime.now()
        # Use existing status if set (e.g. from finish_test), otherwise default to completed
        db_session.status = ts.get('status', 'completed')
        db_session.warnings = ts.get('warnings', 0)
        
        # Calculate and save overall score
        final_score_struct = calculate_mock_score(ts)
        db_session.overall_score = final_score_struct.get('overall_score', 0)
        
        # Save all answers that haven't been saved yet
        answers = ts.get('answers', [])
        questions = ts.get('questions', [])
        
        answers_saved = 0
        for i, answer_data in enumerate(answers):
            if answer_data and answer_data.get('text'):
                # Check if this answer was already saved to DB
                existing = Answer.query.filter_by(
                    session_id=db_id, 
                    question_index=i
                ).first()
                
                if not existing:
                    # Save new answer
                    question_text = questions[i] if i < len(questions) else ""
                    ans_row = Answer(
                        session_id=db_id,
                        question_index=i,
                        question_text=question_text,
                        answer_text=answer_data.get('text', ''),
                        timestamp=datetime.now(),
                        score=answer_data.get('score'),
                        evaluation_comment=answer_data.get('evaluation', {}).get('comment', ''),
                        suggested_improved_answer=answer_data.get('evaluation', {}).get('improved_answer', '')
                    )
                    db.session.add(ans_row)
                    answers_saved += 1
        
        # Save all expressions that haven't been saved yet
        expressions = ts.get('expression_data', [])
        existing_expr_count = Expression.query.filter_by(session_id=db_id).count()
        
        expr_saved = 0
        if len(expressions) > existing_expr_count:
            # Save only new expressions
            for expr in expressions[existing_expr_count:]:
                try:
                    expr_row = Expression(
                        session_id=db_id,
                        emotion=expr.get('emotion'),
                        confidence=expr.get('confidence'),
                        timestamp=datetime.fromisoformat(expr.get('timestamp', datetime.now().isoformat()))
                    )
                    db.session.add(expr_row)
                    expr_saved += 1
                except Exception as e:
                    print(f"⚠️ Error saving expression: {e}")
        
        # Commit all changes
        db.session.commit()
        print(f"✅ Database saved successfully!")
        print(f"   - Answers saved: {answers_saved}")
        print(f"   - Expressions saved: {expr_saved}")
        print(f"   - Overall score: {db_session.overall_score}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error saving to database: {e}")
        db.session.rollback()
        return False


@app.route('/finish-test', methods=['POST'])
def finish_test():
    s_id = session.get('test_session_id')
    user_id = session.get('user_id')
    
    print(f"\n🚀 FINISH TEST CALLED")
    print(f"   Session ID from cookie: {s_id}")
    print(f"   User ID: {user_id}")
    print(f"   Available sessions: {list(test_sessions.keys())}")
    
    if not s_id or s_id not in test_sessions:
        print(f"❌ finish_test: Invalid session {s_id}")
        return jsonify({'error': 'Not authenticated'}), 401

    ts = test_sessions[s_id]
    ts['end_time'] = datetime.now().isoformat()
    # Status can be 'completed' or 'incomplete' based on whether all questions were answered
    total_questions = len(ts.get('questions', []))
    answered_questions = len([a for a in ts.get('answers', []) if a and a.get('text')])
    ts['status'] = 'completed' if answered_questions == total_questions else 'incomplete'

    # Save all session data to database (works for both complete and incomplete)
    save_session_to_database(ts, s_id, user_id)
    
    # Export session to JSON file AND transcript file
    export_session_to_json(ts, s_id, user_id)
    export_session_to_transcript(ts, s_id, user_id)
    
    print(f"\n✅ SESSION SAVED")
    print(f"   Session ID: {s_id}")
    print(f"   User ID: {user_id}")
    print(f"   Status: {ts.get('status')}")
    print(f"   Files saved in: sessions/user_{user_id}/")

    return jsonify({'success': True, 'redirect': url_for('dashboard')})


@app.route('/save-transcript', methods=['POST'])
def save_transcript():
    """Save transcript to file system immediately"""
    s_id = session.get('test_session_id')
    
    if not s_id or s_id not in test_sessions:
        return jsonify({'error': 'No active session'}), 400
    
    ts = test_sessions[s_id]
    user_id = session.get('user_id')
    
    try:
        # Save both JSON and transcript
        json_path = export_session_to_json(ts, s_id, user_id)
        transcript_path = export_session_to_transcript(ts, s_id, user_id)
        
        print(f"💾 Transcript saved:")
        print(f"   JSON: {json_path}")
        print(f"   Transcript: {transcript_path}")
        
        return jsonify({
            'success': True,
            'json_file': json_path,
            'transcript_file': transcript_path
        })
    except Exception as e:
        print(f"❌ Error saving transcript: {e}")
        return jsonify({'error': str(e)}), 500

    return jsonify({'success': True, 'redirect': url_for('dashboard')})




@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))

    s_id = session.get('test_session_id')
    if not s_id or s_id not in test_sessions:
        flash('No test session found!', 'error')
        return redirect(url_for('test_setup'))

    ts = test_sessions[s_id]
    score = calculate_mock_score(ts)
    answers = ts.get('answers', [])
    questions = []
    
    # Calculate actual emotion distribution from expression_data
    expression_data = ts.get('expression_data', [])
    
    # STRICT FILTER: If no answers have been recorded yet (just started), 
    # ignore all "reading time" expressions to show a clean slate.
    if not answers or len([a for a in answers if a]) == 0:
        expression_data = [] # Force empty if no answers yet

    emotion_counts = {'Happy': 0, 'Neutral': 0, 'Nervous': 0}
    
    if expression_data and len(expression_data) > 0:
        valid_expressions = 0
        for expr in expression_data:
            emo = expr.get('emotion', 'Neutral').capitalize() # Ensure capitalized
            
            # Strict mapping as per user request
            if emo == 'Happy':
                emotion_counts['Happy'] += 1
                valid_expressions += 1
            elif emo == 'Neutral':
                emotion_counts['Neutral'] += 1
                valid_expressions += 1
            elif emo == 'Nervous':
                emotion_counts['Nervous'] += 1
                valid_expressions += 1
            else:
                # Map other negative emotions (Sad, Fear, Anger, Disgust) to Nervous
                # per standard emotional profiling in this context
                # or we could ignore them if strict mapping is required.
                # Assuming "emotional nervousness" covers negative stress indicators.
                emotion_counts['Nervous'] += 1
                valid_expressions += 1
        
        total_expressions = valid_expressions # Use counted valid ones
        
        # Only calculate percentages if we have expressions
        if total_expressions > 0:
            happy_pct = round((emotion_counts.get('Happy', 0) / total_expressions * 100))
            neutral_pct = round((emotion_counts.get('Neutral', 0) / total_expressions * 100))
            nervous_pct = round((emotion_counts.get('Nervous', 0) / total_expressions * 100))
            
            # Ensure they sum to 100 (distribute remainder to largest)
            total_pct = happy_pct + neutral_pct + nervous_pct
            if total_pct != 100 and total_pct != 0:
                 # simple adjustment if needed, but rounding usually suffices for display
                 pass

            emotion_percentages = {
                'Happy': happy_pct,
                'Neutral': neutral_pct,
                'Nervous': nervous_pct,
            }
        else:
            # Fallback to zeros if no valid expressions
            emotion_percentages = {'Happy': 0, 'Neutral': 0, 'Nervous': 0}
    else:
        # No expression data - show all zeros
        emotion_percentages = {'Happy': 0, 'Neutral': 0, 'Nervous': 0}
    
    print(f"\n😊 EMOTION DATA:")
    print(f"   Total expressions captured: {len(expression_data)}")
    print(f"   Emotion counts: {emotion_counts}")
    print(f"   Emotion percentages: {emotion_percentages}")
    
    # Get total and answered questions (excluding followup)
    # Count ALL questions (including followups) for the display to show X/15
    total_questions_with_followups = len(ts.get('questions', []))
    total_questions = total_questions_with_followups  # Show all 15, not just 10
    answered_questions = len([a for a in answers if a and a.get('text')])

    for i, q_text in enumerate(ts.get('questions', [])):
        if q_text == "__FOLLOWUP__":
            continue
            
        user_ans = None
        evaluation = None
        
        # Safe access to answers
        if i < len(answers) and answers[i]:
            ans_obj = answers[i]
            
            # 1. If it's a string, try to parse it as dict
            if isinstance(ans_obj, str):
                try:
                    # Try interpreting python literal (e.g. "{'key': 'val'}")
                    ans_obj = ast.literal_eval(ans_obj)
                except:
                    # If failed, maybe it's just a string answer?
                    pass
            
            # 2. If it's a dict (either originally or parsed)
            if isinstance(ans_obj, dict):
                user_ans = ans_obj.get('text', '')
                # Extract evaluation if available
                if 'evaluation' in ans_obj:
                    evaluation = ans_obj['evaluation']
                    # Ensure score is in evaluation dict (might be at top level)
                    if 'score' not in evaluation and 'score' in ans_obj:
                        evaluation['score'] = ans_obj['score']
                else:
                    # Flatten keys - create evaluation dict from top-level keys
                    evaluation = {
                        'score': ans_obj.get('score'),
                        'comment': ans_obj.get('comment'),
                        'improved_answer': ans_obj.get('improved_answer')
                    }
            else:
                # Fallback: Just the string content
                user_ans = str(ans_obj)
        
        questions.append({
            "text": q_text,
            "user_answer": user_ans,
            "evaluation": evaluation
        })
    
    print(f"\n📊 DASHBOARD DATA for {len(questions)} questions:")
    for i, q in enumerate(questions):
        print(f"  Q{i+1}: {q['text'][:50]}...")
        print(f"       Answer: {'Yes' if q['user_answer'] else 'No'}")
        print(f"       Evaluation: {q['evaluation']}")
    
    # ---------------------------------------------------------
    # EMOTION TRENDS CALCULATION (Per Question)
    # ---------------------------------------------------------
    emotion_trends = []
    expressions = ts.get('expression_data', [])
    
    # Sort expressions by timestamp just in case
    expressions.sort(key=lambda x: x.get('timestamp', ''))

    last_end_time = ts.get('start_time')
    
    for i, ans in enumerate(answers):
        if not ans:
            # If no answer and question index > current index, it's a future question -> None
            # If it's a skipped question in the past, maybe 0?
            # For simplicity, if we don't have an answer, let's treat it as "no data" (null) for the graph
            # so the line breaks or stops, rather than dropping to 0.
            emotion_trends.append({'Happy': None, 'Neutral': None, 'Nervous': None})
            continue

        # Determine time window for this question
        # Start: End of previous question (or session start)
        # End: Timestamp of current answer
        current_end_time = ans.get('timestamp')
        
        # Filter expressions in this window
        relevant_exprs = []
        if last_end_time and current_end_time:
            relevant_exprs = [
                e for e in expressions 
                if e.get('timestamp') and last_end_time <= e.get('timestamp') <= current_end_time
            ]
        
        # Calculate Averages
        if relevant_exprs:
            # Initialize sums
            h_sum = n_sum = nerv_sum = 0
            count = len(relevant_exprs)
            
            for e in relevant_exprs:
                emo = e.get('emotion', '').lower()
                conf = float(e.get('confidence', 0))
                
                if emo == 'happy':
                    h_sum += conf
                elif emo == 'neutral':
                    n_sum += conf
                else:
                    # Sad, Angry, Fear, Surprise -> Nervous
                    nerv_sum += conf
            
            emotion_trends.append({
                'Happy': round(h_sum / count, 1),
                'Neutral': round(n_sum / count, 1),
                'Nervous': round(nerv_sum / count, 1)
            })
        else:
            # No data for this segment -> Fallback to previous or 0
            if emotion_trends:
                emotion_trends.append(emotion_trends[-1]) # Repeat last
            else:
                emotion_trends.append({'Happy': 0, 'Neutral': 0, 'Nervous': 0})
        
        # Update start time for next question
        last_end_time = current_end_time
    
    # Fetch previous sessions for the dropdown
    previous_sessions_raw = InterviewSession.query.filter_by(user_id=session['user_id']).order_by(InterviewSession.start_time.desc()).limit(10).all()
    
    # Filter sessions to only include those with actual saved files
    user_folder = os.path.join(SESSIONS_FOLDER, f"user_{session['user_id']}")
    previous_sessions = []
    
    for s in previous_sessions_raw:
        # Check if files exist (support both old flat structure and new folder structure)
        # 1. New structure: sessions/user_X/SESSION_ID/SESSION_ID.json
        new_json_path = os.path.join(user_folder, s.session_key, f"{s.session_key}.json")
        new_txt_path = os.path.join(user_folder, s.session_key, "session_transcript.txt")
        
        # 2. Old structure: sessions/user_X/SESSION_ID.json
        old_json_path = os.path.join(user_folder, f"{s.session_key}.json")
        old_txt_path = os.path.join(user_folder, f"{s.session_key}_report.txt")
        
        if os.path.exists(new_json_path) or os.path.exists(new_txt_path) or \
           os.path.exists(old_json_path) or os.path.exists(old_txt_path):
            previous_sessions.append(s)
    
    # Prepare historical data for the Progress Graph (Oldest -> Newest)
    # We take the same sessions but reverse them for the chart
    progress_data = []
    session_counter = 1
    
    for s in reversed(previous_sessions):
        if s.overall_score is not None:
             # Calculate QA Average from answers
             answers = s.answers
             qa_scores = [a.score for a in answers if a.score is not None]
             qa_avg = round(sum(qa_scores) / len(qa_scores)) if qa_scores else 0
             
             # Calculate Emotion Score from expressions
             expressions = s.expressions
             if expressions:
                 happy_count = sum(1 for e in expressions if e.emotion and e.emotion.capitalize() == 'Happy')
                 neutral_count = sum(1 for e in expressions if e.emotion and e.emotion.capitalize() == 'Neutral')
                 nervous_count = sum(1 for e in expressions if e.emotion and e.emotion.capitalize() in ['Nervous', 'Sad', 'Angry', 'Fear'])
                 total = happy_count + neutral_count + nervous_count
                 
                 if total > 0:
                     # Same logic as live scoring: Happy adds points, Nervous subtracts
                     happy_pct = (happy_count / total) * 100
                     nervous_pct = (nervous_count / total) * 100
                     emotion_impact = happy_pct - nervous_pct
                     # Scale to 0-100 for display (emotion_impact is -100 to +100)
                     emotion_score = round(max(0, min(100, 50 + emotion_impact / 2)))
                 else:
                     emotion_score = 50  # Neutral default
             else:
                 emotion_score = 50
             
             progress_data.append({
                 'date': f'Session {session_counter}',
                 'score': round(s.overall_score),
                 'qa_avg': qa_avg,
                 'emotion_score': emotion_score,
                 'warnings': s.warnings or 0,
                 'session_key': s.session_key
             })
             session_counter += 1
             
    # If explicit current session score isn't in DB yet (it might not be if just running), 
    # we can append the current live score to show "Current" at the end
    # Check if current session ID is in the list
    if not any(d['session_key'] == s_id for d in progress_data):
        progress_data.append({
            'date': f'Session {session_counter}',
            'score': round(score['overall_score']),
            'qa_avg': round(score['qa_average']),
            'emotion_score': round(max(0, min(100, 50 + score['emotion_score'] / 2))),  # Scale emotion_score
            'warnings': ts.get('warnings', 0),
            'session_key': s_id
        })
    
    
    
    
    return render_template('dashboard.html',
                           test_session=ts,
                           test_session_key=s_id,
                           score=score,
                           questions=questions,
                           emotion_percentages=emotion_percentages,
                           total_questions=total_questions,
                           answered_questions=answered_questions,
                           emotion_trends=emotion_trends,
                           previous_sessions=previous_sessions,
                           progress_data=progress_data)


@app.route('/view-session/<int:session_id>')
def view_session(session_id):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    user_id = session['user_id']
    
    # Get session from database
    db_session = InterviewSession.query.filter_by(id=session_id, user_id=user_id).first()
    if not db_session:
        flash('Session not found!', 'error')
        return redirect(url_for('home'))
    
    # Parse the saved data
    try:
        session_data = json.loads(db_session.session_data) if db_session.session_data else {}
        answers_data = json.loads(db_session.answers) if db_session.answers else []
        questions_data = json.loads(db_session.questions) if db_session.questions else []
        expression_data = json.loads(db_session.expression_data) if db_session.expression_data else []
    except:
        session_data = {}
        answers_data = []
        questions_data = []
        expression_data = []
    
    # Calculate emotion distribution from expression_data
    # Map to 3 categories: Happy (Happy+Surprise), Neutral, Nervous (Sad+Anger+Disgust+Fear)
    emotion_counts = {'Happy': 0, 'Neutral': 0, 'Nervous': 0}
    
    # Only count emotions if there's actual expression data
    if expression_data and len(expression_data) > 0:
        for expr in expression_data:
            if isinstance(expr, dict):
                raw_emotion = expr.get('emotion', 'Neutral')
            else:
                raw_emotion = 'Neutral'
            
            # Map to 3 categories based on user requirements
            if raw_emotion in ['Happy', 'Surprise']:
                emotion_counts['Happy'] += 1
            elif raw_emotion == 'Neutral':
                emotion_counts['Neutral'] += 1
            else:  # Sad, Anger, Disgust, Fear -> Nervous
                emotion_counts['Nervous'] += 1
        
        total_expressions = sum(emotion_counts.values())
        if total_expressions > 0:
            # Calculate percentages for 3 emotions
            emotion_percentages = {
                'Happy': round((emotion_counts['Happy'] / total_expressions) * 100),
                'Neutral': round((emotion_counts['Neutral'] / total_expressions) * 100),
                'Nervous': round((emotion_counts['Nervous'] / total_expressions) * 100)
            }
        else:
            emotion_percentages = {'Happy': 0, 'Neutral': 0, 'Nervous': 0}
    else:
        # If no expression data, show all zeros
        emotion_percentages = {'Happy': 0, 'Neutral': 0, 'Nervous': 0}
    
    # ... (previous code) ...
    
    # Format answers and questions - fetch from Answer model for accurate data
    total_questions = len(questions_data)
    
    # Fetch all answers from database for this session
    db_answers = Answer.query.filter_by(session_id=session_id).order_by(Answer.question_index).all()
    answer_dict = {ans.question_index: ans for ans in db_answers}

    # Reconstruct TS object for calculate_mock_score
    ts_reconstructed = {
        'answers': [],
        'questions': questions_data,
        'warnings': db_session.warnings or 0,
        'warning_details': json.loads(db_session.warning_details) if db_session.warning_details else [],
        'expression_data': [],
        'start_time': db_session.start_time.isoformat() if db_session.start_time else None,
        'end_time': db_session.end_time.isoformat() if db_session.end_time else datetime.now().isoformat()
    }

    # Populate answers list for TS (needs to match indexes)
    # We need to ensure the list is long enough for all questions
    ts_answers = [None] * len(questions_data)
    
    for i in range(len(questions_data)):
        ans = answer_dict.get(i)
        if ans:
            ts_answers[i] = {
                'text': ans.answer_text,
                'score': ans.score,
                'evaluation': {
                    'comment': ans.evaluation_comment,
                    'improved_answer': ans.suggested_improved_answer
                }
            }
        else:
            ts_answers[i] = None # Or empty dict
            
    ts_reconstructed['answers'] = ts_answers

    # Populate expression data
    # expression_data variable already loaded at top of function
    ts_reconstructed['expression_data'] = expression_data

    # CALL SHARED SCORING FUNCTION
    print(f"🔄 Recalculating score for View Session {session_id}")
    print(f"   Warnings: {ts_reconstructed['warnings']}")
    
    calculated_score = calculate_mock_score(ts_reconstructed)
    
    print(f"   Calculated Penalty: {calculated_score.get('warning_penalty', 0)}")
    print(f"   Calculated Overall: {calculated_score.get('overall_score', 0)}")

    # Use the calculated score object
    score = calculated_score
    
    # For UI compatibility, ensure fields match what template expects
    # calculate_mock_score returns 'warning_breakdown', 'tips', etc.
    # We might need to map some fields if template uses different names
    # Template uses: score.overall_score, score.qa_average, score.emotion_score, score.warnings, score.warning_penalty

    # Extract useful metrics for the rest of the view
    overall_score = score['overall_score']
    qa_average = score['qa_average']
    warning_penalty = score.get('warning_penalty', 0)
    warnings = score['warnings']
    answered_questions = score['answered_questions']
    
    # Recalculate Emotion Percentages for the Graph (kept for display)
    # Map to 3 categories: Happy, Neutral, Nervous
    emotion_counts = {'Happy': 0, 'Neutral': 0, 'Nervous': 0}
    if expression_data:
        for expr in expression_data:
            val = expr.get('emotion', 'Neutral')
            if val in ['Happy', 'Surprise']:
                emotion_counts['Happy'] += 1
            elif val == 'Neutral':
                emotion_counts['Neutral'] += 1
            else:
                emotion_counts['Nervous'] += 1
                
    total_expr = sum(emotion_counts.values()) or 1
    emotion_percentages = {
        'Happy': round((emotion_counts['Happy'] / total_expr) * 100),
        'Neutral': round((emotion_counts['Neutral'] / total_expr) * 100),
        'Nervous': round((emotion_counts['Nervous'] / total_expr) * 100)
    }

    # Prepare questions list for template
    questions = []
    for i, q_text in enumerate(questions_data):
        if q_text == "__FOLLOWUP__":
            continue
        
        db_answer = answer_dict.get(i)
        user_ans = {
            "text": db_answer.answer_text if db_answer else "",
            "score": db_answer.score if db_answer else None,
            "evaluation": {
                 "comment": db_answer.evaluation_comment,
                 "improved_answer": db_answer.suggested_improved_answer
            } if db_answer and db_answer.score is not None else None
        }
        
        questions.append({
            "text": q_text, 
            "user_answer": user_ans.get("text"),
            "evaluation": user_ans.get("evaluation")
        })

    # Calculate emotion trends for graph (per-question emotion averages)
    emotion_trends = []
    for i in range(total_questions):
        # Get all expressions for this question
        question_expressions = [expr for expr in expressions_data if expr.get('question_index') == i]
        
        if question_expressions:
            # Calculate average emotions for this question
            happy_sum = sum(1 for e in question_expressions if e.get('emotion') == 'Happy')
            neutral_sum = sum(1 for e in question_expressions if e.get('emotion') == 'Neutral')
            nervous_sum = sum(1 for e in question_expressions if e.get('emotion') == 'Nervous')
            total = len(question_expressions)
            
            emotion_trends.append({
                'Happy': round((happy_sum / total) * 100, 1) if total > 0 else 0,
                'Neutral': round((neutral_sum / total) * 100, 1) if total > 0 else 0,
                'Nervous': round((nervous_sum / total) * 100, 1) if total > 0 else 0
            })
        else:
            # No expression data for this question
            emotion_trends.append({'Happy': 0, 'Neutral': 0, 'Nervous': 0})
    
    return render_template('dashboard.html',
                           test_session=session_data,
                           test_session_key=f"view-{session_id}",
                           score=score,
                           questions=questions,
                           emotion_percentages=emotion_percentages,
                           emotion_trends=emotion_trends,
                           total_questions=total_questions,
                           answered_questions=answered_questions,
                           is_previous_session=True)


@app.route('/interview-history')
def interview_history():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    user_id = session['user_id']
    # Get all sessions for this user, ordered by most recent first
    sessions = InterviewSession.query.filter_by(user_id=user_id).order_by(InterviewSession.start_time.desc()).all()
    
    # Format session data
    formatted_sessions = []
    for s in sessions:
        qa_scores = [ans.score for ans in s.answers if ans.score is not None]
        qa_average = round(sum(qa_scores) / len(qa_scores)) if qa_scores else 0
        
        # Hardcode total to 15 as per standard interview structure
        total_questions = 15 
        answered_count = len([a for a in s.answers if a.answer_text])
        
        # Determine status dynamically if needed, or rely on DB
        # Re-calculate status just to be sure for display
        status = 'completed' if answered_count >= total_questions else 'incomplete'
        
        formatted_sessions.append({
            'session_key': s.session_key,
            'start_time': s.start_time,
            'overall_score': s.overall_score or 0,
            'qa_average': qa_average,
            'warnings': s.warnings or 0,
            'answered': answered_count,
            'total': total_questions,
            'status': status
        })
    
    return render_template('interview_history.html', sessions=formatted_sessions)


@app.route('/delete-session/<session_key>', methods=['POST'])
def delete_session(session_key):
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    try:
        user_id = session['user_id']
        # Find the session
        # Ensure it belongs to the logged-in user for security
        db_session = InterviewSession.query.filter_by(session_key=session_key, user_id=user_id).first()
        
        if not db_session:
            return jsonify({'error': 'Session not found'}), 404
            
        # 1. Delete from Filesystem
        import shutil
        session_folder = os.path.join(SESSIONS_FOLDER, f"user_{user_id}", session_key)
        if os.path.exists(session_folder):
            try:
                shutil.rmtree(session_folder)
                print(f"📂 Deleted session folder: {session_folder}")
            except Exception as e:
                print(f"⚠️ Warning: Could not delete session folder {session_folder}: {e}")
        else:
            # Check for old structure if new one doesn't exist
            # sessions/user_X/SESSION_ID.json and sessions/user_X/SESSION_ID_report.txt
            old_json = os.path.join(SESSIONS_FOLDER, f"user_{user_id}", f"{session_key}.json")
            old_txt = os.path.join(SESSIONS_FOLDER, f"user_{user_id}", f"{session_key}_report.txt")
            if os.path.exists(old_json): os.remove(old_json)
            if os.path.exists(old_txt): os.remove(old_txt)
            print(f"📂 Checked and cleaned old structure for: {session_key}")

        # 2. Delete from Database (cascade will handle answers/expressions)
        db.session.delete(db_session)
        db.session.commit()
        
        print(f"🗑️ Deleted session from DB: {session_key}")
        return jsonify({'success': True, 'message': 'Session deleted successfully'})
        
    except Exception as e:
        print(f"❌ Error deleting session: {e}")
        db.session.rollback()
        return jsonify({'error': str(e)}), 500


@app.route('/download_report/<session_key>')
def download_report(session_key):
    """Generate HTML interview report with dark theme design"""
    # Fetch session data
    db_session = InterviewSession.query.filter_by(session_key=session_key).first()
    if not db_session:
        flash("Session not found!", "error")
        return redirect(url_for('test_setup'))

    # 1. DATA PREPARATION - Emotion Analysis
    # Fix: Use 'expressions' relationship instead of legacy 'expression_data' column
    expression_data = db_session.expressions
    
    emotion_counts = {'Happy': 0, 'Neutral': 0, 'Nervous': 0}
    if expression_data:
        for expr in expression_data:
            # expr is an Expression object, not a dict
            raw = expr.emotion if hasattr(expr, 'emotion') else 'Neutral'
            if raw in ['Happy', 'Surprise']: 
                emotion_counts['Happy'] += 1
            elif raw == 'Neutral': 
                emotion_counts['Neutral'] += 1
            else: 
                emotion_counts['Nervous'] += 1
    
    total_expr = sum(emotion_counts.values()) or 1
    happy_pct = round((emotion_counts['Happy'] / total_expr) * 100)
    neutral_pct = round((emotion_counts['Neutral'] / total_expr) * 100)
    nervous_pct = round((emotion_counts['Nervous'] / total_expr) * 100)
    
    # Calculate confidence level (based on Happy + Neutral vs Nervous)
    confidence_level = happy_pct + (neutral_pct * 0.5)
    confidence_level = min(100, max(10, confidence_level))
    
    # Calculate composure (inverse of nervousness)
    composure = 100 - nervous_pct

    # 2. SCORING AND VALIDATION
    qa_scores = [ans.score for ans in db_session.answers if ans.score is not None]
    # STRICT FIX: Only generate report data if answers exist. 
    # Ignoring total_expr prevents "Stable tone" feedback when user hasn't spoken.
    has_data = len(qa_scores) > 0
    
    if has_data:
        qa_avg = round(sum(qa_scores) / len(qa_scores)) if qa_scores else 0
        overall_score = db_session.overall_score or 0
    else:
        qa_avg = 0
        overall_score = 0
    
    # 3. GAUGE VISUALIZATION DATA
    # Calculate SVG arc path for semi-circular gauge
    percentage = overall_score
    if percentage < 40:
        gauge_color = '#ef4444'  # Red
    elif percentage < 70:
        gauge_color = '#f97316'  # Orange
    else:
        gauge_color = '#10b981'  # Green
    
    # Arc length calculation (semi-circle = 251.2 total length)
    arc_length = 251.2
    filled_length = (percentage / 100) * arc_length
    gauge_dasharray = f"{filled_length} {arc_length}"
    
    # ... (previous code) ...

    # 4. DYNAMIC CONTENT GENERATION (AI-POWERED)
    summary_text = ""
    performance_category = "No Data Available"
    
    observations = {
        'communication': [],
        'confidence': [],
        'technical': [],
        'composure': []
    }
    recommendations = []
    
    if has_data:
        # Determine category
        if overall_score >= 80:
            performance_category = "Optimal — Hire Requested"
        elif overall_score >= 60:
            performance_category = "Average — Needs Improvement"
        else:
            performance_category = "Critical — Retraining Required"

        try:
            # Prepare context for Gemini
            qa_context = []
            for ans in db_session.answers:
                if ans.answer_text:
                    qa_context.append(f"Q: {ans.question_text[:50]}... A: {ans.answer_text[:200]}...")
            
            prompt = f"""
            Generate a personalized interview report for a candidate with:
            - Overall Score: {overall_score}/100
            - Emotion Profile: Happy {happy_pct}%, Neutral {neutral_pct}%, Nervous {nervous_pct}%
            - Performance: {performance_category}
            - Warnings: {db_session.warnings} (Looking away, etc.)
            - QA Snippets: {json.dumps(qa_context)}

            Return ONLY valid JSON with this structure:
            {{
              "summary": "2-3 sentences summarizing their performance, behavior, and key strengths/weaknesses. Be specific to the content.",
              "communication": ["3 specific bullet points about their communication style, clarity, and structure"],
              "confidence": ["3 specific bullet points about their confidence, tone, and eye contact"],
              "composure": ["3 specific bullet points about their composure, stress levels, and pacing"],
              "recommendations": ["4 actionable tips to improve"]
            }}
            """
            
            model = genai.GenerativeModel('gemini-1.5-flash')
            response = model.generate_content(prompt)
            text = response.text.replace('```json', '').replace('```', '').strip()
            ai_data = json.loads(text)
            
            # Use AI generated content
            summary_text = ai_data.get('summary', "Summary generation failed.")
            observations['communication'] = ai_data.get('communication', [])
            observations['confidence'] = ai_data.get('confidence', [])
            observations['composure'] = ai_data.get('composure', [])
            recommendations = ai_data.get('recommendations', [])
            
            print(f"✅ Generated Dynamic Report for {session_key}")
            
        except Exception as e:
            print(f"⚠️ AI Report Gen Failed: {e}. Falling back to static.")
            # FALLBACK TO STATIC LOGIC
            composure_text = "stable and composed presence" if nervous_pct < 30 else "mixed level of composure"
            delivery_text = "consistent delivery" if qa_avg > 60 else "varying delivery"
            stress_text = "no visible stress indicators" if nervous_pct < 20 else "some signs of hesitation"
            structure_issue = "lack of structured responses" if qa_avg < 60 else "needs for deeper elaboration"
            
            summary_text = (
                f"The candidate demonstrates a <span class='font-semibold text-[#3d4559]'>{composure_text}</span>, "
                f"with {delivery_text} and {stress_text}. However, overall performance is influenced by "
                f"<span class='font-semibold text-[#3d4559]'>{structure_issue}</span>."
            )
            
            observations['communication'] = [
                "Structured responses" if qa_avg > 70 else "Lacked structure in responses",
                "Complete answers" if qa_avg > 60 else "Incomplete answers observed",
                "Clear articulation" if qa_avg > 50 else "Ideas not clearly articulated"
            ]
            observations['confidence'] = [
                "Stable tone of voice" if nervous_pct < 30 else "Unstable tone detected",
                "No hesitation" if nervous_pct < 50 else "Minor hesitation noted",
                "No signs of stress" if nervous_pct < 20 else "Visible signs of stress"
            ]
            observations['composure'] = [
                "Calm and steady demeanor" if nervous_pct < 40 else "Nervous demeanor",
                "Consistent speech pace" if nervous_pct < 40 else "Rushed speech pace",
                "No emotional fluctuations" if nervous_pct < 30 else "Emotional fluctuations detected"
            ]
            recommendations = [
                "Practice structured responses",
                "Improve answer clarity",
                "Avoid incomplete replies",
                "Conduct additional mock interviews"
            ]

    else:
        summary_text = "Insufficient data recorded during the session. No answers were provided or analyzed."
        recommendations = ["Complete a full session to generate recommendations."]
    
    # 5. AI INTERPRETATION SUMMARY (Static for now, or could be dynamic too)
    ai_summary = []
    if has_data:
        ai_summary = [
            {
                'label': 'Confidence',
                'value': 'Good' if happy_pct > 30 else 'Needs Work'
            },
            {
                'label': 'Clarity',
                'value': 'Satisfactory' if qa_avg > 60 else 'Needs Improvement'
            },
            {
                'label': 'Structure',
                'value': 'Strong' if qa_avg > 70 else 'Weak'
            },
            {
                'label': 'Professional Tone',
                'value': 'Moderate'
            }
        ]
    
    # ... (rest of metadata and render) ...

    # 6. METADATA
    metadata = {
        'candidate_id': session_key,
        'session_type': 'Mock Interview',
        'evaluation_mode': 'AI-Based Behavioral & Verbal Analysis',
        'report_date': datetime.now().strftime('%d %b %Y')
    }
    
    # 9. RENDER TEMPLATE
    html_content = render_template(
        'report_template.html',
        overall_score=overall_score,
        qa_avg=qa_avg,
        confidence_level=confidence_level,
        composure=composure,
        happy_pct=happy_pct,
        neutral_pct=neutral_pct,
        nervous_pct=nervous_pct,
        gauge_color=gauge_color,
        gauge_dasharray=gauge_dasharray,
        performance_category=performance_category,
        summary_text=summary_text,
        observations=observations,
        ai_summary=ai_summary,
        recommendations=recommendations,
        has_data=has_data,
        metadata=metadata
    )
    
    # 10. RETURN AS DOWNLOADABLE HTML
    response = make_response(html_content)
    response.headers['Content-Type'] = 'text/html; charset=utf-8'
    
    # User Request: "just name it as report... In bracket the two digits of Session idea"
    # Format: Report (XX).html
    short_id = str(session_key)[:2]
    response.headers['Content-Disposition'] = f'attachment; filename="Report ({short_id}).html"'
    
    # Check if 'view' mode is requested (inline display)
    view_mode = request.args.get('view') == 'true'
    if view_mode:
        response.headers['Content-Disposition'] = 'inline'
    
    return response




# -------------------------------------------------------------------
# Helper functions for scoring
# -------------------------------------------------------------------


def generate_mock_feedback(score):
    if score >= 90:
        return "Excellent performance! Strong communication and professionalism."
    elif score >= 80:
        return "Very good! Minor improvements in delivery could help."
    elif score >= 70:
        return "Good! Provide more detailed examples and reduce hesitations."
    elif score >= 60:
        return "Fair. Practice responses and improve your setup."
    else:
        return "Needs improvement. Practice more and ensure a proper environment."


def generate_tips_from_warnings(warning_breakdown):
    tips = []
    
    if warning_breakdown.get('no_face_detected', 0) > 0:
        tips.append("Ensure your face is clearly visible and well-lit throughout the interview")
    
    if warning_breakdown.get('multiple_faces', 0) > 0:
        tips.append("Conduct interviews in a private space with no other people visible")
    
    if warning_breakdown.get('looking_away', 0) > 0:
        tips.append("Maintain eye contact by looking at the camera while speaking")
    
    if warning_breakdown.get('head_turned', 0) > 0:
        tips.append("Keep your head facing forward towards the camera")
    
    # Default tips if no specific warnings
    if not tips:
        tips = [
            "Practice speaking clearly and confidently",
            "Maintain good eye contact with the camera",
            "Prepare examples for common interview questions",
            "Keep your background clean and professional"
        ]
    
    return tips



@app.route('/predict-expression', methods=['POST'])
@limiter.limit("30 per minute")
def predict_expression_live():
    data = request.json
    img_base64 = data.get("frame")
    s_id = session.get("test_session_id")

    if not img_base64:
        return jsonify({"error": "No frame"}), 400

    try:
        # Convert base64 → PIL image
        img_bytes = base64.b64decode(img_base64.split(",")[1])
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
        
        # Convert to numpy for MediaPipe face detection
        import numpy as np
        img_rgb = np.array(img)

        # ====== FACE ANALYSIS (Count, Smile, Neutral) ======
        # Now returns 4 values: num_faces, is_smiling, is_neutral_geom, face_detected
        num_faces, is_smiling, is_neutral_geom, face_detected = analyze_face_properties(img_rgb)
        
        # ====== 15-SECOND GRACE PERIOD ======
        # Check if we're within 15 seconds of the current question starting
        grace_period_active = False
        if s_id in test_sessions:
            ts = test_sessions[s_id]
            question_start_time = ts.get('question_start_time')
            if question_start_time:
                from datetime import datetime
                time_since_question = (datetime.now() - question_start_time).total_seconds()
                if time_since_question < 15:  # 15 second grace period
                    grace_period_active = True
        
        # Add warnings for multiple faces or no face (ONLY if grace period expired)
        if num_faces > 1 and not grace_period_active:
            # Check cooldown (5 seconds)
            warning_msg = f"Multiple faces detected: {num_faces}"
            
            ts = test_sessions.get(s_id)
            should_warn = False
            
            if ts:
                last_time = ts.get('last_warning_time')
                now = datetime.now()
                
                if last_time is None or (now - last_time).total_seconds() > 5:
                    should_warn = True
                    ts['last_warning_time'] = now # Update timestamp
                    ts['warnings'] += 1
                    ts['warning_details'].append({
                        'type': 'multiple_faces',
                        'timestamp': now.isoformat(),
                        'question_number': ts.get('current_question', 0) + 1,
                        'face_count': num_faces
                    })
                    print(f"⚠️ {warning_msg} (Warning #{ts['warnings']})")
                else:
                    print(f"⏳ Multiple faces detected, but cooldown active (last warning: {last_time})")
            
            # If we should warn, include the warning message. 
            # If cooldown is active, DO NOT send the warning message to frontend (prevents toast spam).
            response_data = {
                "emotion": "Unknown",
                "confidence": 0.0,
                "num_faces": num_faces
            }
            
            if should_warn:
                response_data["warning"] = warning_msg
                
            return jsonify(response_data)
        
        if not face_detected and not grace_period_active:
            print("⚠️ No face detected")
            if s_id in test_sessions:
                test_sessions[s_id]['warnings'] += 1
                test_sessions[s_id]['warning_details'].append({
                    'type': 'no_face_detected',
                    'timestamp': datetime.now().isoformat(),
                    'question_number': test_sessions[s_id].get('current_question', 0) + 1
                })
            return jsonify({
                "emotion": "Unknown",
                "confidence": 0.0,
                "num_faces": 0,
                "warning": "No face detected"
            })

        # ====== EMOTION PREDICTION ======
        # Preprocess (same transform you trained with)
        img_tensor = transform(img).unsqueeze(0).to(device)

        # Predict using your model
        with torch.no_grad():
            output = model(img_tensor)
            prob = torch.softmax(output, dim=1)
            pred_idx = torch.argmax(prob, dim=1).item()

        # Map fine-grained class index to coarse emotion (Happy, Neutral, Nervous)
        emotion = fine_to_coarse[pred_idx]
        confidence = float(prob[0][pred_idx].item())

        # ====== SMILE OVERRIDE ======
        # If heuristic detected a smile/teeth, force 'Happy' interpretation if model is unsure or wrong
        # We trust geometry (lips stretching) more than the model for "Happy"
        # ====== HEURISTIC OVERRIDES ======
        # 1. SMILE -> HAPPY
        if is_smiling:
            print(f"✨ SMILE DETECTED (Geom): Overriding {emotion} -> Happy")
            emotion = "Happy"
            confidence = max(0.95, confidence)
            
        # 2. GEOMETRIC NEUTRAL -> NEUTRAL
        # If model says Nervous (e.g. slight frown or bias) but geometry says Neutral
        elif is_neutral_geom and emotion == 'Nervous':
             # Only override if model isn't SUPER confident (e.g. < 85%)
             if confidence < 0.85:
                 print(f"😐 NEUTRAL GEOMETRY: Overriding Nervous -> Neutral")
                 emotion = "Neutral"
                 confidence = max(0.80, confidence)
        
        # DEBUG: Log all probabilities to understand model output
        all_probs = {i: float(prob[0][i].item()) for i in range(7)}
        emotion_labels = {0: "Happy", 1: "Surprise", 2: "Sad", 3: "Anger", 4: "Disgust", 5: "Fear", 6: "Neutral"}
        print(f"\n🎯 FULL MODEL OUTPUT:")
        for i in range(7):
            print(f"   {i} ({emotion_labels[i]}): {all_probs[i]:.2%} -> Maps to: {fine_to_coarse[i]}")
        print(f"   ✅ Predicted: {emotion} ({confidence:.2%})")
        
        # ====== EMOTION SMOOTHING (to reduce flickering) ======
        if s_id in test_sessions:
            smoothed_emotion = smooth_emotion_prediction(s_id, emotion, confidence, window_size=3)
        else:
            smoothed_emotion = emotion

        print(f"🎭 Final emotion (after smoothing): {smoothed_emotion}")

        # Save expression to session (use smoothed emotion)
        if s_id in test_sessions:
            # STRICT GATE: Only save if session has started
            if test_sessions[s_id].get('started'):
                test_sessions[s_id]["expression_data"].append({
                    "emotion": smoothed_emotion,
                    "confidence": confidence,
                    "timestamp": datetime.now().isoformat(),
                    "raw_emotion": emotion  # Store raw for debugging
                })
            else:
                # Optional: debug log to confirm we are IGNORING this data
                # print(f"🚫 Ignoring emotion {smoothed_emotion} - Session not started")
                pass
        
        # Save to database
        db_id = test_sessions[s_id].get('db_id') if s_id in test_sessions else None
        if db_id:
            db_session = InterviewSession.query.get(db_id)
            if db_session:
                expr = Expression(
                    session_id=db_session.id,
                    emotion=smoothed_emotion,
                    confidence=confidence,
                    timestamp=datetime.now()
                )
                db.session.add(expr)
                db.session.commit()

        return jsonify({
            "emotion": smoothed_emotion,
            "confidence": round(confidence * 100, 1),  # Return as percentage
            "num_faces": num_faces
        })

    except Exception as e:
        print("LIVE expression error:", e)
        return jsonify({"error": "Failed", "details": str(e)}), 500


@app.route('/api/get-emotion-data', methods=['GET'])
def get_emotion_data():
    """
    API endpoint to get current emotion data and confidence score dynamically
    Returns updated emotion percentages and confidence for real-time dashboard updates
    """
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401

    s_id = session.get('test_session_id')
    if not s_id or s_id not in test_sessions:
        return jsonify({'error': 'No active session'}), 400

    ts = test_sessions[s_id]
    score = calculate_mock_score(ts)
    answers = ts.get('answers', [])
    
    # Calculate emotion distribution from expression_data
    expression_data = ts.get('expression_data', [])
    emotion_counts = {'Happy': 0, 'Nervous': 0}  # Only 2 categories now
    
    if expression_data and len(expression_data) > 0:
        for expr in expression_data:
            emo = expr.get('emotion', 'Nervous')
            # Map ANY old emotion to our new 2-category system
            if emo == 'Happy':
                emotion_counts['Happy'] += 1
            else:
                # Everything else (Neutral, Sad, Angry, Nervous, etc.) → Nervous
                emotion_counts['Nervous'] += 1
        
        total_expressions = sum(emotion_counts.values())
        
        if total_expressions > 0:
            # Calculate percentages
            happy_pct = round((emotion_counts.get('Happy', 0) / total_expressions * 100))
            nervous_pct = round((emotion_counts.get('Nervous', 0) / total_expressions * 100))
            
            emotion_percentages = {
                'Happy': happy_pct,
                'Nervous': nervous_pct,
            }
        else:
            emotion_percentages = {'Happy': 0, 'Nervous': 0}
            emotion_percentages = {'Happy': 0, 'Nervous': 0}
    
    total_questions = len(ts.get('questions', []))
    answered_questions = len([a for a in answers if a and a.get('text')])
    
    return jsonify({
        'success': True,
        'emotion_percentages': emotion_percentages,
        'emotion_score': score.get('emotion_score', 0),
        'total_questions': total_questions,
        'answered_questions': answered_questions,
        'questions_completed': f"{answered_questions}/{total_questions}"
    })


@app.route('/settings')
def settings():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('settings.html')

# -------------------------------------------------------------------
# DEBUG ENDPOINT - Test emotion prediction on sample image
# -------------------------------------------------------------------
@app.route('/debug-emotion', methods=['GET'])
def debug_emotion():
    """
    Debug endpoint - shows current emotion mapping and model status
    """
    return jsonify({
        'status': 'Model loaded and ready',
        'emotion_mapping': fine_to_coarse,
        'emotion_weights': EMOTION_WEIGHT,
        'smoothing_window_size': 3,
        'active_sessions': len(test_sessions),
        'message': 'Use /predict-expression POST endpoint with frame data to test'
    })

# -------------------------------------------------------------------
# ==================== Avatar Upload Route ====================
@app.route('/upload_avatar', methods=['POST'])
def upload_avatar():
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    if 'avatar' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['avatar']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Create uploads directory if it doesn't exist
    upload_dir = os.path.join(app.root_path, 'static', 'uploads', 'avatars')
    os.makedirs(upload_dir, exist_ok=True)
    
    # Save file as user_<id>.png
    filename = f"user_{session['user_id']}.png"
    filepath = os.path.join(upload_dir, filename)
    file.save(filepath)
    
    return jsonify({
        'success': True,
        'url': url_for('static', filename=f'uploads/avatars/{filename}')
    })

@app.route('/update_profile', methods=['POST'])
def update_profile():
    if 'user_id' not in session:
        flash('Please login first', 'error')
        return redirect(url_for('login'))
    
    # Get form data
    full_name = request.form.get('full_name', '').strip()
    email = request.form.get('email', '').strip()
    bio = request.form.get('bio', '').strip()
    
    # Update session
    if full_name:
        session['user_name'] = full_name
    if email:
        session['user_email'] = email
    if bio:
        session['user_bio'] = bio
    
    # Update database
    user = User.query.get(session['user_id'])
    if user:
        if full_name:
            user.name = full_name
        if email:
            user.email = email
        # If you have a bio field in User model, update it here
        # user.bio = bio
        db.session.commit()
    
    flash('Profile updated successfully!', 'success')
    return redirect(url_for('settings'))


# ============================================================================
# NEW: HYBRID EMOTION DETECTION API ENDPOINTS
# Added: 2026-01-24 for improved emotion detection accuracy
# Purpose: Combine ResEmoteNet model with Gemini Vision LLM validation
# ============================================================================

@app.route('/api/predict_emotion', methods=['POST'])
@limiter.limit("20 per minute")
def api_predict_emotion():
    """
    NEW ENDPOINT: Predict emotion using ResEmoteNet model
    
    Request JSON:
    {
        "image": "base64_encoded_image_data"
    }
    
    Response JSON:
    {
        "emotion": "Happy" | "Neutral" | "Nervous",
        "confidence": 0.0-1.0,
        "source": "resemotenet"
    }
    """
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Decode base64 image
        import base64
        import io
        import tempfile
        import os
        
        image_data = data['image']
        # Remove data URL prefix if present
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # Save to temporary file (predict_emotion expects file path)
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
            temp_path = tmp_file.name
            image.save(temp_path)
        
        try:
            # Use existing predict_emotion function (expects file path)
            emotion, confidence = predict_emotion(temp_path)
            
            # predict_emotion returns "Happy" or "Nervous"
            # Map to 3 categories: Happy, Neutral, Nervous
            # If confidence is low, classify as Neutral
            if confidence < 0.6:
                final_emotion = "Neutral"
                final_confidence = 0.7
            elif emotion == "Happy":
                final_emotion = "Happy"
                final_confidence = confidence
            else:  # Nervous
                final_emotion = "Nervous"
                final_confidence = confidence
            
            return jsonify({
                'emotion': final_emotion,
                'confidence': float(final_confidence),
                'source': 'resemotenet'
            })
        finally:
            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)
    
    except Exception as e:
        print(f"Error in predict_emotion API: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/api/validate_emotion_llm', methods=['POST'])
def api_validate_emotion_llm():
    """
    NEW ENDPOINT: Validate emotion using Gemini Vision LLM
    
    Request JSON:
    {
        "image": "base64_encoded_image_data",
        "current_emotion": "Happy" | "Neutral" | "Nervous" (optional)
    }
    
    Response JSON:
    {
        "emotion": "Happy" | "Neutral" | "Nervous",
        "confidence": 0.0-1.0,
        "reasoning": "brief explanation",
        "source": "gemini_vision",
        "agrees_with_model": true/false (if current_emotion provided)
    }
    """
    try:
        data = request.get_json()
        if not data or 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        image_data = data['image']
        current_emotion = data.get('current_emotion', None)
        
        # Remove data URL prefix if present
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        # Prepare Gemini Vision prompt
        prompt = """Analyze this person's facial expression and classify their emotion as ONE of these three categories:

1. **Happy**: Smiling, positive expression, relaxed or raised eyebrows
2. **Neutral**: Calm, relaxed face, no strong emotion, normal expression
3. **Nervous**: Worried, tense, furrowed/lowered eyebrows, frightened, anxious, stressed

Focus on:
- Eyebrow position (raised = happy/neutral, furrowed/lowered = nervous)
- Mouth expression (smile = happy, neutral = neutral, tight/tense = nervous)
- Overall facial tension and stress indicators
- Eye expression (wide = nervous/happy, relaxed = neutral)

Respond ONLY with valid JSON in this exact format:
{"emotion": "Happy|Neutral|Nervous", "confidence": 0.0-1.0, "reasoning": "brief 1-sentence explanation"}"""

        # Call Gemini Vision API
        import base64
        
        # Configure Gemini with vision model
        vision_model = genai.GenerativeModel('gemini-1.5-flash')
        
        # Prepare image for Gemini
        image_part = {
            "mime_type": "image/jpeg",
            "data": image_data
        }
        
        # Generate response
        response = vision_model.generate_content([prompt, image_part])
        response_text = response.text.strip()
        
        # Parse JSON response
        import json
        # Remove markdown code blocks if present
        if '```json' in response_text:
            response_text = response_text.split('```json')[1].split('```')[0].strip()
        elif '```' in response_text:
            response_text = response_text.split('```')[1].split('```')[0].strip()
        
        llm_result = json.loads(response_text)
        
        # Validate response
        emotion = llm_result.get('emotion', 'Neutral')
        if emotion not in ['Happy', 'Neutral', 'Nervous']:
            emotion = 'Neutral'
        
        confidence = float(llm_result.get('confidence', 0.7))
        reasoning = llm_result.get('reasoning', 'No reasoning provided')
        
        # Check agreement with model prediction
        agrees = (emotion == current_emotion) if current_emotion else None
        
        return jsonify({
            'emotion': emotion,
            'confidence': confidence,
            'reasoning': reasoning,
            'source': 'gemini_vision',
            'agrees_with_model': agrees
        })
    
    except Exception as e:
        print(f"Error in validate_emotion_llm API: {e}")
        # Fallback to neutral if LLM fails
        return jsonify({
            'emotion': 'Neutral',
            'confidence': 0.5,
            'reasoning': f'LLM validation failed: {str(e)}',
            'source': 'gemini_vision_fallback',
            'agrees_with_model': None
        }), 200  # Return 200 to allow graceful degradation


# ============================================================================
# END OF NEW HYBRID EMOTION DETECTION ENDPOINTS
# ============================================================================


# ============================================================================
# SESSION MANAGEMENT & EXPORT
# ============================================================================

@app.route('/cleanup-sessions', methods=['POST'])
def cleanup_sessions():
    """Delete all sessions from database and filesystem for a fresh start"""
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    try:
        user_id = session['user_id']
        
        # Delete all sessions from database for this user
        sessions_to_delete = InterviewSession.query.filter_by(user_id=user_id).all()
        for s in sessions_to_delete:
            db.session.delete(s)  # Cascade will delete answers and expressions
        db.session.commit()
        
        # Delete all files in user's sessions folder
        user_folder = os.path.join(SESSIONS_FOLDER, f'user_{user_id}')
        if os.path.exists(user_folder):
            import shutil
            shutil.rmtree(user_folder)
            os.makedirs(user_folder, exist_ok=True)
        
        return jsonify({'success': True, 'message': 'All sessions cleaned up successfully'}), 200
    
    except Exception as e:
        print(f"Error during cleanup: {e}")
        return jsonify({'error': str(e)}), 500



@app.route('/export-session-transcript/<session_key>', methods=['POST'])
def export_session_transcript(session_key):
    """Export session transcript to sessions/user_X/SESSION_ID/session_transcript.txt"""
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    try:
        # Get session from database
        db_session = InterviewSession.query.filter_by(session_key=session_key).first()
        if not db_session or db_session.user_id != session['user_id']:
            return jsonify({'error': 'Session not found'}), 404
        
        # Create session-specific folder: sessions/user_X/SESSION_ID/
        user_id = session['user_id']
        session_folder = os.path.join(SESSIONS_FOLDER, f'user_{user_id}', session_key)
        os.makedirs(session_folder, exist_ok=True)
        
        # Export transcript with "No answer provided" format
        transcript_path = os.path.join(session_folder, 'session_transcript.txt')
        with open(transcript_path, 'w', encoding='utf-8') as f:
            f.write(f"Interview Session: {session_key}\n")
            f.write(f"Date: {db_session.start_time.strftime('%Y-%m-%d %H:%M:%S') if db_session.start_time else 'N/A'}\n")
            f.write(f"Overall Score: {db_session.overall_score:.1f}%\n" if db_session.overall_score else "Overall Score: Not calculated\n")
            f.write(f"\n{'='*60}\n\n")
            
            # Get all answers ordered by question index
            answers = sorted(db_session.answers, key=lambda a: a.question_index)
            
            for ans in answers:
                f.write(f"Question {ans.question_index + 1}:\n")
                f.write(f"{ans.question_text}\n\n")
                
                # Show "No answer provided" for empty answers
                if ans.answer_text and ans.answer_text.strip():
                    f.write(f"Answer:\n{ans.answer_text}\n\n")
                else:
                    f.write(f"Answer: No answer provided\n\n")
                
                if ans.score is not None:
                    f.write(f"Score: {ans.score:.1f}%\n")
                if ans.evaluation_comment:
                    f.write(f"Feedback: {ans.evaluation_comment}\n")
                
                f.write(f"\n{'-'*60}\n\n")
        
        return jsonify({
            'success': True,
            'message': 'Transcript exported successfully',
            'path': transcript_path
        }), 200
    
    except Exception as e:
        print(f"Export error: {e}")
        return jsonify({'error': str(e)}), 500



def export_session_to_transcript(ts, session_key, user_id):
    """
    Export session transcript to a text file in a dedicated session folder
    Format: sessions/user_<id>/<session_key>/transcript.txt
    """
    try:
        # Create user-specific folder and session-specific folder
        # e.g. sessions/user_123/SID_XYZ123/
        user_folder = os.path.join(SESSIONS_FOLDER, f"user_{user_id}")
        session_folder = os.path.join(user_folder, session_key)
        os.makedirs(session_folder, exist_ok=True)
        
        filepath = os.path.join(session_folder, "session_transcript.txt")
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(f"Interview Session: {session_key}\n")
            f.write(f"Date: {ts.get('start_time')}\n")
            f.write(f"Overall Score: {ts.get('overall_score', 'N/A')}\n")
            f.write(f"{'='*60}\n\n")
            
            questions = ts.get('questions', [])
            answers = ts.get('answers', [])
            
            for i, question in enumerate(questions):
                if question == "__FOLLOWUP__":
                    continue
                
                f.write(f"Question {i + 1}:\n")
                f.write(f"{question}\n\n")
                
                # Check for answer
                answer_text = "No answer provided"
                if i < len(answers) and answers[i]:
                    if isinstance(answers[i], dict):
                         if answers[i].get('text'):
                             answer_text = answers[i].get('text')
                    elif isinstance(answers[i], str) and answers[i].strip():
                         answer_text = answers[i]
                
                f.write(f"Answer:\n{answer_text}\n\n")
                f.write(f"{'-'*60}\n\n")
                
        print(f"✅ Transcript exported to: {filepath}")
        return filepath
    except Exception as e:
        print(f"❌ Error exporting transcript: {e}")
        return None

# -------------------------------------------------------------------
# AI Career Coach Routes
# -------------------------------------------------------------------

@app.route('/ai-coach')
def ai_coach():
    if 'user_id' not in session:
        return redirect(url_for('login'))
        
    user_id = session['user_id']
    
    # Fetch all previous sessions to populate the dropdown
    previous_sessions = InterviewSession.query.filter_by(user_id=user_id).order_by(InterviewSession.start_time.desc()).all()
    
    # Format the sessions for presentation
    formatted_sessions = []
    for s in previous_sessions:
        if s.start_time:
             formatted_date = s.start_time.strftime("%b %d, %Y")
        else:
             formatted_date = "Unknown Date"
             
        formatted_sessions.append({
             'id': s.id,
             'date': formatted_date
        })

    return render_template('ai_coach.html', previous_sessions=formatted_sessions)

@app.route('/ai-coach/history', methods=['GET'])
def ai_coach_history():
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
    
    user_id = session['user_id']
    messages = ChatMessage.query.filter_by(user_id=user_id).order_by(ChatMessage.timestamp.asc()).all()
    
    msg_list = []
    for msg in messages:
        msg_list.append({
            'role': msg.role,
            'content': msg.content,
            'timestamp': msg.timestamp.isoformat()
        })
        
    return jsonify({'messages': msg_list})

@app.route('/ai-coach/chat', methods=['POST'])
def ai_coach_chat():
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
        
    user_id = session['user_id']
    data = request.json
    user_message = data.get('message', '').strip()
    session_id_filter = data.get('session_id', 'general') # Get selected session
    
    if not user_message:
        return jsonify({'error': 'No message provided'}), 400
        
    # 1. Save user message to DB
    user_msg_db = ChatMessage(user_id=user_id, role='user', content=user_message)
    db.session.add(user_msg_db)
    db.session.commit()
    
    # 2. Get past chat history for context
    history = ChatMessage.query.filter_by(user_id=user_id).order_by(ChatMessage.timestamp.asc()).all()
    
    # 3. Retrieve Interview Context Based on Selection
    interview_context = ""
    target_session = None
    
    if session_id_filter != 'general':
        # Find specific session
        target_session = InterviewSession.query.filter_by(id=session_id_filter, user_id=user_id).first()
    else:
        # Find the most recent session for general context
        target_session = InterviewSession.query.filter_by(user_id=user_id).order_by(InterviewSession.start_time.desc()).first()

    if target_session:
        # Always include resume
        if target_session.resume_text:
            interview_context += f"Candidate's Resume:\n{target_session.resume_text}\n\n"

        # Always include the full assessment report (score, emotion, warnings)
        interview_context += "=== INTERVIEW ASSESSMENT REPORT ===\n"
        interview_context += f"Overall Score: {round(target_session.overall_score, 1) if target_session.overall_score is not None else 'Not available'}/100\n"
        interview_context += f"Warnings Triggered: {target_session.warnings or 0}\n"

        # Calculate emotion breakdown from expression data
        expressions = Expression.query.filter_by(session_id=target_session.id).all()
        if expressions:
            total_expr = len(expressions)
            happy_count = sum(1 for e in expressions if e.emotion == 'Happy')
            nervous_count = total_expr - happy_count
            interview_context += f"Emotion Analysis: {round(happy_count/total_expr*100)}% Confident/Happy, {round(nervous_count/total_expr*100)}% Nervous\n"

        interview_context += "\n"

        # Always include full Q&A transcript with per-question scores and feedback
        answers = Answer.query.filter_by(session_id=target_session.id).order_by(Answer.question_index.asc()).all()
        if answers:
            interview_context += "=== INTERVIEW Q&A TRANSCRIPT ===\n"
            for i, ans in enumerate(answers):
                interview_context += f"Q{i+1}: {ans.question_text}\n"
                interview_context += f"Candidate's Answer: {ans.answer_text or 'No answer provided'}\n"
                if ans.score is not None:
                    interview_context += f"Score: {round(ans.score)}/100\n"
                if ans.evaluation_comment:
                    interview_context += f"AI Feedback: {ans.evaluation_comment}\n"
                if ans.suggested_improved_answer:
                    interview_context += f"Suggested Better Answer: {ans.suggested_improved_answer}\n"
                interview_context += "\n"

    # 4. Prepare payload for Ollama
    system_content = "You are an expert AI Career Coach. You help the user prepare for interviews, improve their resume, and provide career advice. Be encouraging, concise, and format your responses with Markdown for readability."
    if interview_context:
         system_content += f"\n\nHere is context about the candidate:\n{interview_context}"

    system_prompt = {
        "role": "system",
        "content": system_content
    }
    
    messages_payload = [system_prompt]
    for msg in history:
        messages_payload.append({
            "role": msg.role,
            "content": msg.content
        })
        
    # 4. Call Local Ollama (mistral)
    try:
        response = requests.post(
            'http://localhost:11434/api/chat',
            json={
                "model": "mistral",
                "messages": messages_payload,
                "stream": False
            },
            timeout=60
        )
        response.raise_for_status()
        resp_data = response.json()
        ai_message = resp_data.get('message', {}).get('content', '')
        
        # 5. Save AI response to DB
        if ai_message:
            ai_msg_db = ChatMessage(user_id=user_id, role='assistant', content=ai_message)
            db.session.add(ai_msg_db)
            db.session.commit()
            
            return jsonify({'message': ai_message})
        else:
            return jsonify({'error': 'Empty response from AI'}), 500
            
    except Exception as e:
        print(f"Error calling Ollama: {e}")
        return jsonify({'error': 'Failed to communicate with AI Coach'}), 500

@app.route('/ai-coach/clear', methods=['POST'])
def ai_coach_clear():
    if 'user_id' not in session:
        return jsonify({'error': 'Not authenticated'}), 401
        
    user_id = session['user_id']
    ChatMessage.query.filter_by(user_id=user_id).delete()
    db.session.commit()
    
    return jsonify({'success': True, 'message': 'Chat history cleared'})

# ==================== Auto-Initialize DB for Render ====================
with app.app_context():
    try:
        db.create_all()
        print("✔ Database tables created (if they didn't exist).")
    except Exception as e:
        print(f"⚠️ Warning: Database initialization failed: {e}")

# -------------------------------------------------------------------
# Resume Analyzer Route
# -------------------------------------------------------------------

@app.route('/resume-analyzer', methods=['GET', 'POST'])
def resume_analyzer():
    if 'user_id' not in session:
        return redirect(url_for('login'))
        
    analysis_result = None
    error_message = None

    if request.method == 'POST':
        if 'resume' not in request.files:
            error_message = "No file uploaded."
        else:
            file = request.files['resume']
            if file.filename == '':
                error_message = "No file selected."
            elif file and file.filename.endswith('.pdf'):
                # Save temporarily
                filename = secure_filename(file.filename)
                unique_filename = f"{uuid.uuid4().hex}_{filename}"
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
                
                try:
                    file.save(filepath)
                    
                    # Extract text
                    resume_text = pdf_to_text(filepath)
                    
                    # Call local Ollama Mistral (does NOT use Gemini API key)
                    raw_response = analyze_resume_with_ollama(resume_text)
                    
                    # Parse JSON safely
                    analysis_result = safe_json_load(raw_response)
                    
                    if not analysis_result:
                         error_message = "Failed to parse analyzer response. Please try again."
                         
                except Exception as e:
                    print(f"Error analyzing resume: {e}")
                    error_message = f"An error occurred: {str(e)}"
                finally:
                    # Clean up file
                    if os.path.exists(filepath):
                        os.remove(filepath)
            else:
                error_message = "Invalid file format. Please upload a PDF."
                
    return render_template('resume_analyzer.html', 
                           analysis_result=analysis_result, 
                           error_message=error_message)


# -------------------------------------------------------------------
# SEO Routes
# -------------------------------------------------------------------
@app.route('/robots.txt')
def robots():
    response = Response("User-agent: *\nDisallow:\nSitemap: " + url_for('sitemap', _external=True), mimetype="text/plain")
    return response

@app.route('/sitemap.xml')
def sitemap():
    """Generate sitemap.xml dynamically."""
    pages = []
    
    # Static pages
    for rule in app.url_map.iter_rules():
        if "GET" in rule.methods and len(rule.arguments) == 0:
            if rule.endpoint not in ['static', 'reset_db_route', 'check_setup', 'test_setup']:
                pages.append(url_for(rule.endpoint, _external=True))
    
    sitemap_xml = """<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
"""
    for page in pages:
        sitemap_xml += f"""  <url>
    <loc>{page}</loc>
    <changefreq>weekly</changefreq>
    <priority>0.8</priority>
  </url>
"""
    sitemap_xml += "</urlset>"
    return Response(sitemap_xml, mimetype="application/xml")

@app.route('/reset-db')
def reset_db_route():
    try:
        db.drop_all()
        db.create_all()
        return "Database has been RESET successfully. You can now Sign Up."
    except Exception as e:
        return f"Error resetting DB: {e}"


if __name__ == '__main__':
    try:
        app.run(debug=True)
    except KeyboardInterrupt:
        pass
    finally:
        # Explicit cleanup to prevent "NoneType" and "RuntimeError" on shutdown
        if 'face_landmarker' in globals() and face_landmarker:
            try:
                face_landmarker.close()
                face_landmarker = None
                print("\n✔ Session terminated successfully.")
            except Exception:
                pass
