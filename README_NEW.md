# AI Voice Detection API (Unified Model)

A FastAPI-based REST API for detecting AI-generated voices using a unified TensorFlow CNN model with LFCC (Linear Frequency Cepstral Coefficients) features.

## 🚀 Features

- **Unified Model**: Single model for all languages (no language parameter needed)
- **LFCC Features**: 64 coefficients with 64 time frames for better AI detection
- **Async Processing**: High-performance async endpoints with thread pool execution
- **MAX Aggregation**: Uses maximum chunk score for sensitive AI detection
- **Explainability**: Technical explanations based on layer activations
- **Caching**: SHA256-based request caching with 1-hour TTL
- **GZip Compression**: 70% payload size reduction
- **Performance Monitoring**: Built-in metrics and latency tracking

## 📋 Requirements

- Python 3.9+
- 4 CPU cores, 8GB RAM (minimum)
- TensorFlow 2.15.0
- librosa 0.10.1

## 🛠️ Installation

### 1. Clone the Repository

```bash
git clone <repository-url>
cd final
```

### 2. Create Virtual Environment

```bash
python3.9 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup Environment Variables

```bash
cp .env.example .env
# Edit .env and set your API_KEY
```

## 📊 Training the Model

### Step 1: Prepare Dataset

Organize your audio files:
```
training/dataset/
├── human/   # Human voice samples
└── ai/      # AI-generated voice samples
```

### Step 2: Extract LFCC Features

```bash
python training/feature_extraction.py
```

This will:
- Extract LFCC features using sliding windows (4s window, 2s hop)
- Save features to `training/X_features.npy`
- Save labels to `training/y_labels.npy`

### Step 3: Train Model

```bash
python training/train_model_tensorflow.py
```

Training configuration:
- Batch size: 32
- Epochs: 100 (with early stopping)
- Learning rate: 0.0001
- Architecture: (11,1) → (1,11) → (3,3) CNN kernels
- Parameters: ~97,729
- Expected accuracy: 90-98%

Model will be saved to `saved_model/voice_ai_detector.pt`

## 🚀 Running the API

### Development Mode

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Production Mode

```bash
python server_production.py
```

## 📡 API Endpoints

### 1. Voice Detection (Primary)

**POST** `/api/voice-detection`

Request:
```json
{
  "audioFormat": "mp3",
  "audioBase64": "BASE64_ENCODED_AUDIO"
}
```

Response:
```json
{
  "status": "success",
  "classification": "AI_GENERATED",
  "confidenceScore": 0.95,
  "explanation": "High spectral irregularities detected..."
}
```

Headers:
- `x-api-key: YOUR_API_KEY`

### 2. Health Check

**GET** `/health`

Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model": "Unified model for all languages"
}
```

### 3. Metrics

**GET** `/metrics`

Response:
```json
{
  "total_requests": 1000,
  "cache_hit_rate": "85.00%",
  "average_latency_ms": 450.23
}
```

### 4. Clear Cache

**POST** `/clear-cache`

Headers:
- `x-api-key: YOUR_API_KEY`

## 🔧 Configuration

### Environment Variables (.env)

```bash
# API Settings
API_KEY=sk_test_123456789
HOST=0.0.0.0
PORT=8000

# Cache Settings
ENABLE_CACHE=true
CACHE_SIZE=1000
CACHE_TTL=3600

# Performance
MAX_WORKERS=1

# TensorFlow
TF_CPP_MIN_LOG_LEVEL=2
OMP_NUM_THREADS=4
```

### Audio Processing Parameters

```python
SAMPLE_RATE = 16000  # Hz
N_LFCC = 64         # LFCC coefficients
WINDOW_DURATION = 4.0  # seconds
HOP_DURATION = 2.0     # seconds (50% overlap)
MAX_AUDIO_DURATION = 10.0  # seconds
```

### Prediction Thresholds

```python
HIGH_CONFIDENCE_THRESHOLD = 0.85  # 85%
STANDARD_THRESHOLD = 0.50         # 50%
```

## 📈 Performance Specifications

### Expected Latency
- Mean: 400-600ms
- P95: < 900ms
- P99: < 1300ms

### Throughput
- Sequential: 2-3 req/s
- Parallel: 8-12 req/s
- With cache (30% hit): 12-18 req/s

### Memory Usage
- Base: 1.5 GB
- With model: 2.0 GB
- Under load: 2.5-3.0 GB

## 🐳 Deployment

### Systemd Service (Linux)

1. Copy service file:
```bash
sudo cp voice-detection.service /etc/systemd/system/
```

2. Update paths in service file to match your installation

3. Enable and start:
```bash
sudo systemctl daemon-reload
sudo systemctl enable voice-detection
sudo systemctl start voice-detection
```

4. Check status:
```bash
sudo systemctl status voice-detection
journalctl -u voice-detection -f
```

### Docker Deployment

```bash
# Build image
docker build -t ai-voice-detection .

# Run container
docker run -d -p 8000:8000 \
  -e API_KEY=your_key_here \
  --name voice-api \
  ai-voice-detection
```

## 🧪 Testing

### Test API with cURL

```bash
# Health check
curl http://localhost:8000/health

# Voice detection
curl -X POST http://localhost:8000/api/voice-detection \
  -H "x-api-key: sk_test_123456789" \
  -H "Content-Type: application/json" \
  -d '{
    "audioFormat": "mp3",
    "audioBase64": "YOUR_BASE64_AUDIO"
  }'
```

### Python Test Script

```python
import requests
import base64

# Read audio file
with open("test_audio.mp3", "rb") as f:
    audio_base64 = base64.b64encode(f.read()).decode()

# Make request
response = requests.post(
    "http://localhost:8000/api/voice-detection",
    headers={"x-api-key": "sk_test_123456789"},
    json={
        "audioFormat": "mp3",
        "audioBase64": audio_base64
    }
)

print(response.json())
```

## 🔍 Key Design Decisions

### LFCC vs MFCC
- **LFCC**: Linear-scale filterbank preserves high-frequency details
- Better for detecting AI artifacts in high-frequency ranges

### MAX Aggregation
- Uses maximum score across all audio chunks
- More sensitive to brief AI-generated segments
- Better than average for mixed audio

### Architecture
- **(11,1) kernel**: Captures frequency patterns (spectral path)
- **(1,11) kernel**: Captures temporal patterns (timing path)
- **(3,3) kernel**: Combined spectro-temporal features
- **GlobalAveragePooling**: Reduces parameters by 43x vs Flatten

## 📚 Documentation

See detailed specifications:
- [UNIFIED_MODEL_BACKEND_SPEC.txt](UNIFIED_MODEL_BACKEND_SPEC.txt)
- [COMPLETE_MODEL_TRAINING_SPECIFICATION.txt](COMPLETE_MODEL_TRAINING_SPECIFICATION.txt)

## 🐛 Troubleshooting

### High Latency
- Check CPU usage: `htop`
- Clear cache: `POST /clear-cache`
- Add swap space or upgrade server

### Out of Memory
- Reduce `CACHE_SIZE` in .env
- Add swap file: `sudo fallocate -l 2G /swapfile`
- Restart service

### Service Won't Start
- Check logs: `journalctl -u voice-detection -n 50`
- Verify model file exists: `ls -lh saved_model/`
- Check Python environment: `which python`

## 📄 License

[Your License Here]

## 👥 Contributing

[Contributing guidelines]

## 📞 Support

For issues and questions, please [create an issue](your-repo-url/issues).

---

**Version**: 2.0.0  
**Last Updated**: February 2026
