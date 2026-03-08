# 🎙️ Voice AI Evaluation Pipeline

A professional, deterministic, and modular framework for Evaluating Voice AI systems on accuracy, latency, and semantic alignment.

---

## 🌟 Key Features
- **Deterministic AI Judge**: Uses **Ollama (Phi-3)** with fixed seeds and zero temperature to ensure consistent, repeatable scoring.
- **High-Performance Transcription**: Powered by **Faster-Whisper** for rapid and accurate Speech-to-Text.
- **Comprehensive Metrics**:
    - **End-to-End Latency**: Measured from audio input to final score.
    - **WER (Word Error Rate)**: Rigorous accuracy check using standard text normalization.
    - **Semantic Similarity**: Qualitative scoring (1-5) to detect meaningful divergence even when words differ.
    - **Hallucination Detection**: LLM-based grounding check to identify "made-up" information.
- **Professional Reports**: Generates structured JSON reports and clean terminal summaries.

---

## 🛠️ Tech Stack
- **Language**: Python 3.11+
- **STT Engine**: CTranslate2 (Faster-Whisper)
- **LLM Engine**: Ollama (Phi-3)
- **Verification**: PyTest

---

## 🚀 Quick Start

### 1. Prerequisites
Install [Ollama](https://ollama.com) and pull the judge model:
```bash
ollama pull phi3
```

Ensure `ffmpeg` is installed:
```bash
brew install ffmpeg
```

### 2. Setup
```bash
# Create stable environment
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run Evaluation
1. Put your audio files in `data/audio/`.
2. Update `data/ground_truth.json` with the expected text.
3. Execute:
```bash
python main.py
```

---

## 📂 Architecture
```text
core/         # Orchestration & Pipeline logic
metrics/      # Scoring modules (WER, Similarity, Hallucination)
models/       # Engine wrappers (Whisper, Ollama)
data/         # Input audio/JSON and output reports
tests/        # Unit and logic verification tests
```

---

## 💡 Engineering Notes
- **Determinism**: We use `seed: 42` and `temperature: 0` in the LLM judge calls to ensure that the same audio always results in the same score.
- **Latency**: Our latency metric is truly end-to-end, measuring the time taken for both transcription and judgment.
- **Normalization**: We strip punctuation and casing before calculating WER to focus on word-level accuracy.

---
*Developed for professional Voice AI assessment.*
# urakesh09
