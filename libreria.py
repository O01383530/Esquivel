import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

# Cargar archivo de audio
audio_path = '1.1.wav'  # asegúrate que esté en el mismo directorio o da ruta completa
y, sr = librosa.load(audio_path, sr=None)

# ---------- 1. ESPECTROGRAMA ----------
plt.figure(figsize=(10, 4))
D = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
librosa.display.specshow(D, sr=sr, x_axis='time', y_axis='linear')
plt.colorbar(format='%+2.0f dB')
plt.title('🎛️ Espectrograma (frecuencias lineales)')
plt.tight_layout()
plt.show()

# ---------- 2. MEL-ESPECTROGRAMA ----------
plt.figure(figsize=(10, 4))
S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
S_dB = librosa.power_to_db(S, ref=np.max)
librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel')
plt.colorbar(format='%+2.0f dB')
plt.title('🎚️ Mel-Espectrograma (escala perceptual)')
plt.tight_layout()
plt.show()

# ---------- 3. MFCC ----------
plt.figure(figsize=(10, 4))
mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
librosa.display.specshow(mfccs, x_axis='time')
plt.colorbar()
plt.title('🎵 MFCCs (Coeficientes cepstrales en escala Mel)')
plt.tight_layout()
plt.show()
