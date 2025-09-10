import os
import numpy as np
import ffmpeg
from scipy.io import wavfile
import matplotlib.pyplot as plt

# --------- FUNCIONES ---------
def convert_m4a_to_wav(input_path, output_path, fs=16000):
    try:
        ffmpeg.input(str(input_path)).output(str(output_path), ac=1, ar=fs).run(overwrite_output=True, quiet=True)
        print(f"Convertido: {input_path.name} → {output_path.name}")
    except ffmpeg.Error as e:
        print(f"Error al convertir {input_path.name}: {e}")

def trim_silence(signal, fs, frame_len=320, hop=128, energy_thresh=1e-5):
    energies = []
    for start in range(0, len(signal) - frame_len, hop):
        frame = signal[start:start + frame_len]
        energies.append(np.sum(frame ** 2))
    energies = np.array(energies)
    valid = np.where(energies > energy_thresh)[0]
    if valid.size == 0:
        return signal
    start_sample = valid[0] * hop
    return signal[start_sample:]

def pre_emphasis(signal, alpha=0.95):
    return np.append(signal[0], signal[1:] - alpha * signal[:-1])

# --------- PROCESAMIENTO ---------
data_dir = r"C:\Users\oflos\Documents\Pro 8\Esquivel\audios"
labels = [1, 2, 3, 4, 5]  # Puedes expandir hasta 10 si ya los tienes
audios = []

for lbl in labels:
    for idx in range(1, 11):
        base_name = f"{lbl}.{idx}"
        wav_path = os.path.join(data_dir, base_name + ".wav")
        m4a_path = os.path.join(data_dir, base_name + ".m4a")

        if not os.path.exists(wav_path):
            if os.path.exists(m4a_path):
                convert_m4a_to_wav(m4a_path, wav_path)
            else:
                print(f"Archivo no encontrado: {base_name}.m4a ni .wav")
                continue

        fs, signal = wavfile.read(wav_path)
        if fs != 16000:
            raise ValueError(f"{base_name}.wav tiene fs={fs}, debe ser 16000 Hz.")

        if signal.dtype != np.float32:
            signal = signal.astype(np.float32) / np.iinfo(signal.dtype).max

        signal = trim_silence(signal, fs)
        signal = pre_emphasis(signal)  # <-- Filtro de preénfasis
        audios.append((lbl, signal, fs))

print(f"\n✅ Cargados {len(audios)} audios tras preprocesamiento.")
lbl0, sig0, _ = audios[1]
print(f"Duración ≈{len(sig0)/fs:.3f} s (audio 1.2)")

# --------- VISUALIZACIÓN ---------
pares = [(1, 1), (1, 2)]
plt.figure(figsize=(8, 5))

for k, (etiq, toma) in enumerate(pares):
    idx_audio = (etiq - 1) * 10 + (toma - 1)
    lbl, sig, fs = audios[idx_audio]
    t = np.arange(len(sig)) / fs
    n_cut = int(0.1 * fs)

    plt.subplot(2, 1, k + 1)
    plt.plot(t[:n_cut], sig[:n_cut], lw=1)
    plt.title(f"Forma de onda {etiq}.{toma}.wav (primeros 104 ms, con preénfasis)")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud")
    plt.grid(True)

plt.tight_layout()
plt.show()
