import os
import torch
import torch.nn as nn
import numpy as np
import librosa
import glob

# ===============================
# Configuration
# ===============================
MODEL_PATH = "saved_model/voice_ai_detector.pt"
TEST_FOLDER = "test data"
SAMPLE_RATE = 16000
N_MELS = 128
MAX_PAD_LEN = 128
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ===============================
# CNN Model Definition
# ===============================
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, (1,7), padding=(0,3)),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, (7,1), padding=(3,0)),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ===============================
# Preprocessing Function
# ===============================
def preprocess_audio(file_path):
    try:
        # Load audio
        y, sr = librosa.load(file_path, sr=SAMPLE_RATE)
        
        # Consistent length fix (pad or truncate if needed before mel spec logic, 
        # or handle mel spec output directly. Let's do mel spec first as length applies to time steps)
        
        # Compute Mel Spectrogram
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=N_MELS)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        
        # Expected shape: (n_mels, time) -> (128, time)
        # We need specific time steps = MAX_PAD_LEN (128)
        
        if mel_db.shape[1] < MAX_PAD_LEN:
            pad_width = MAX_PAD_LEN - mel_db.shape[1]
            mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode='constant')
        else:
            mel_db = mel_db[:, :MAX_PAD_LEN]
            
        # Reshape to (1, 128, 128) -> Channel, Freq, Time
        # Looking at audio_utils.py: X = np.transpose(X, (0, 3, 1, 2)) where X was (N, 128, 128, 1)
        # Assuming original was (N, Time, Freq, 1) or (N, Freq, Time, 1)?
        # If librosa gives (Freq, Time), and we want (Channel, Freq, Time) or (Channel, Time, Freq)?
        # Let's re-read Step 24 carefully.
        # X = np.load("training/X_features.npy") -> Shape (N, 128, 128, 1) usually (Time, Freq, Channels) for images?
        # Transpose (0, 3, 1, 2) -> (N, Channels, 128[dim1], 128[dim2])
        # If X was (N, 128[dim1], 128[dim2], 1[dim3]), then transpose makes it (N, 1, 128, 128).
        # So dim1 and dim2 are preserved.
        # If Mel Spec is (128, Time), and we force Time=128.
        # So it is (128, 128).
        # So input should be (1, 128, 128).
        
        input_tensor = torch.tensor(mel_db, dtype=torch.float32).unsqueeze(0).unsqueeze(0) 
        # (1, 1, 128, 128) Batch, Channel, Freq, Time
        
        return input_tensor
        
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

# ===============================
# Inference Logic
# ===============================
def run_tests():
    # Load Model
    print("Loading model...")
    model = CNNModel().to(DEVICE)
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at {MODEL_PATH}")
        return

    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.eval()
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Failed to load model weights: {e}")
        return

    # Helper function to get prediction
    def predict(tensor):
        with torch.no_grad():
            tensor = tensor.to(DEVICE)
            output = model(tensor)
            # Output is logits. Sigmoid for probability.
            prob = torch.sigmoid(output).item()
            return prob

    # Iterate over files
    print(f"\nProcessing files in '{TEST_FOLDER}':\n")
    
    files = glob.glob(os.path.join(TEST_FOLDER, "*"))
    
    # Filter for audio extensions
    audio_extensions = {'.wav', '.mp3', '.flac', '.ogg', '.m4a'}
    audio_files = [f for f in files if os.path.splitext(f)[1].lower() in audio_extensions]
    
    if not audio_files:
        print("No audio files found in 'test data'.")
        return

    print(f"{'Filename':<30} | {'Prediction':<10} | {'Confidence':<10}")
    print("-" * 60)

    for file_path in audio_files:
        filename = os.path.basename(file_path)
        tensor = preprocess_audio(file_path)
        
        if tensor is not None:
            prob = predict(tensor)
            label = "AI" if prob > 0.5 else "Human"
            confidence = prob if prob > 0.5 else 1 - prob
            
            # Print row
            print(f"{filename:<30} | {label:<10} | {confidence:.4f}")

if __name__ == "__main__":
    run_tests()
