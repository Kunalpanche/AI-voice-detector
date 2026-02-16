import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

SAMPLE_RATE = 16000
N_MELS = 128

def show_spectrogram(audio_path):
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=N_MELS
    )

    mel_db = librosa.power_to_db(mel, ref=np.max)

    plt.figure(figsize=(10, 4))
    librosa.display.specshow(
        mel_db,
        sr=sr,
        x_axis="time",
        y_axis="mel",
        cmap="viridis"
    )

    plt.colorbar(format="%+2.0f dB")
    plt.title("Mel-Spectrogram")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    audio_path = input("Enter path to audio file: ")
    show_spectrogram(audio_path)
 
