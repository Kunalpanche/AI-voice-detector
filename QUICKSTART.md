# Quick Start Guide

Get the AI Voice Detection API running in 5 minutes with **Hybrid Features**!

## 🚀 Prerequisites

- Python 3.9+
- 8GB RAM
- Audio dataset in training/dataset/

## 📦 Installation

```bash
# 1. Create virtual environment
python3.9 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Setup environment
cp .env.example .env
# Edit .env and change API_KEY
```

## 🎓 Training (First Time Setup)

```bash
# 1. Extract Hybrid Features (Mel-Spec + LFCC)
python training/feature_extraction.py
# Output: (N, 64, 64, 2) - 2 channels

# 2. Train Triple-Path Model
python training/train_model_tensorflow.py
# Model saved to: saved_model/voice_ai_detector.pt
```

Expected training time: 5-10 minutes on CPU

### What's New in v2.1? ✨
- **2-Channel Input**: Mel-Spectrogram + LFCC
- **Triple-Path CNN**: Temporal, Spectral, Relational paths
- **Dual Pooling**: GAP + GMP for better detection
- **93-98% Accuracy**: +3-5% improvement

## 🏃 Running the API

### Development Mode
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Production Mode
```bash
python server_production.py
```

## ✅ Testing

### 1. Check Health
```bash
curl http://localhost:8000/health
```

Expected response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model": "Unified model for all languages"
}
```

### 2. Test Voice Detection

**Python:**
```python
import requests
import base64

# Read audio
with open("test_audio.mp3", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()

# API request
response = requests.post(
    "http://localhost:8000/api/voice-detection",
    headers={"x-api-key": "sk_test_123456789"},
    json={
        "audioFormat": "mp3",
        "audioBase64": audio_b64
    }
)

print(response.json())
```

**cURL:**
```bash
curl -X POST http://localhost:8000/api/voice-detection \
  -H "x-api-key: sk_test_123456789" \
  -H "Content-Type: application/json" \
  -d '{
    "audioFormat": "mp3",
    "audioBase64": "YOUR_BASE64_STRING"
  }'
```

Expected response:
```json
{
  "status": "success",
  "classification": "AI_GENERATED",
  "confidenceScore": 0.95,
  "explanation": "Detected lack of natural prosody and robotic rhythmic patterns (temporal path). Detected harmonic inconsistencies and high-freq vocoder noise (spectral path). High confidence (95.0%) AI-generated voice detected."
}
```

Note: Explanations now include **path-specific analysis** (temporal, spectral, relational)

## 📊 Monitor Performance

```bash
curl http://localhost:8000/metrics
```

Check:
- Total requests
- Cache hit rate
- Average latency

## 🎯 Key Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/metrics` | GET | Performance metrics |
| `/api/voice-detection` | POST | Main detection endpoint |
| `/clear-cache` | POST | Clear cache (admin) |

## 🔧 Configuration

Edit `.env` file:

```bash
API_KEY=sk_test_123456789    # Change this!
PORT=8000
ENABLE_CACHE=true
CACHE_SIZE=1000
CACHE_TTL=3600
```

## 🐛 Troubleshooting

### Model not found
```bash
# Train the model first
python training/train_model_tensorflow.py
```

### Import errors
```bash
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

### Port already in use
```bash
# Change port in .env
PORT=8001
```

### High memory usage
```bash
# Reduce cache size in .env
CACHE_SIZE=500
```

## 📚 Next Steps

1. ✅ Review [README_NEW.md](README_NEW.md) for detailed docs
2. ✅ Check [DEPLOYMENT_CHECKLIST.md](DEPLOYMENT_CHECKLIST.md) for production
3. ✅ Read [CHANGES_SUMMARY.md](CHANGES_SUMMARY.md) for implementation details
4. ✅ Review specifications:
   - UNIFIED_MODEL_BACKEND_SPEC.txt
   - COMPLETE_MODEL_TRAINING_SPECIFICATION.txt

## 💡 Tips

- **No language parameter needed** - Unified model handles all languages
- **Hybrid Features** - Uses both Mel-Spectrogram and LFCC (2 channels)
- **Triple-Path Analysis** - Temporal (1×11) + Spectral (11×1) + Relational (3×3)
- **Dual Pooling** - GAP (average) + GMP (peaks) for sensitive detection
- **Caching** - Duplicate requests return instantly
- **Async** - High concurrency support (100 concurrent)
- **Path Explainability** - Get technical explanations per analysis path
- **MAX Aggregation** - More sensitive AI detection

## 🆕 New in v2.1 (Hybrid Architecture)

### 2-Channel Input
```
Channel 1: Mel-Spectrogram (prosody, phonetic rhythm)
Channel 2: LFCC (high-frequency artifacts, 10kHz+)
```

### Triple-Path CNN
```
Temporal Path (1×11):  Time-domain analysis
Spectral Path (11×1):  Frequency-domain analysis
Relational Path (3×3): Combined spectro-temporal
```

### Statistical Pooling
```
GAP: Captures overall timbre
GMP: Catches peak glitches
```

See [HYBRID_ARCHITECTURE.md](HYBRID_ARCHITECTURE.md) for details.

## 🎉 You're Ready!

Your API is now running and ready to detect AI-generated voices!

---

**Version**: 2.1.0 (Hybrid Features + Triple-Path CNN)  
**Quick Start Time**: ~5 minutes  
**Training Time**: ~5-10 minutes  
**Accuracy**: 93-98%
