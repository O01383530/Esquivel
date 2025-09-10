import os
import numpy as np
from scipy.io import wavfile
import matplotlib.pyplot as plt

"""
Una señal de voz es originalmente continua en tiempo y amplitud.

Para procesarla en un computador la convertimos a digital tomando muestras cada Ts=116000Ts=160001 s.

El teorema de muestreo de Nyquist nos dice que para reconstruir frecuencias hasta fmaxfmax sin aliasing, necesitamos
fs>2fmax
fs>2fmax

La voz humana tiene energía relevante hasta ≈8 kHz, de ahí que fs=16fs=16 kHz sea adecuado.

Nos equivocamos y guardamos todos los audios en formato .m4a y para convertirlos a formato .wav hicimos lo siguiente:
1) sudo apt install ffmpeg
2) Navegamos a la carpeta donde están los audios y ejecutamos:
for f in *.m4a; do   ffmpeg -i "$f" -ac 1 -ar 16000 "${f%.m4a}.wav"; done
3) Nos quedaron los archivos originales y para borrarlos ejecutamos:rm *.m4a

Nos dimos cuenta quenuestros audios tenian mucho silencio al principio, así que los recortamos.
Para eso creamos la funcion trim_silence que recorta el silencio inicial de las señales en nuestros audios.

Despues pasamos a la implementacion de la funcion de pre-emphasis que aplica un filtro pre-énfasis. 
Esto analisa el audio y realza los componentes de alta frecuencia (sonidos como "s" "t" y la "f"), mismos que normalmentes estan en menores amplitudes.
El espectro de la voz decae aproximadamente 6 dB/octava. 
Con pre-énfasis “aplanamos” el espectro para que los algoritmos posteriores (LPC, ventanas, detección de segmentos) tengan más información útil en bandas altas.

Luego pasamos a la parte del framing. Como la voz no es estaiconaria (sus caracteristicas cambian: tono, volumen, sonido etc)
partimos en frames la señal para poder analizar en realidad que tanto esta cambiando y asi poder preparar el audio para el analisis posterior."""


def trim_silence(signal, fs, frame_len=320, hop=128, energy_thresh=1e-5):
    """
    Recorta el silencio inicial de las señales en nuestros audios.
    - Calcula energía por frame 
    - Encuentra el primer frame cuya energía supera un threshold.
    - Devuelve signal[start_sample:].
    """
    energies = []
    for start in range(0, len(signal)-frame_len, hop):
        frame = signal[start:start+frame_len]
        energies.append(np.sum(frame**2))
    energies = np.array(energies)

    # Primer índice donde la energía excede el umbral
    valid = np.where(energies > energy_thresh)[0]
    if valid.size == 0:
        return signal  
    start_sample = valid[0] * hop
    return signal[start_sample:]

#--------------------------------------------------------------------------------------------

def pre_emphasis(signal, coef=0.95):
    """
    Aplica un filtro pre-énfasis:
      H_p(z) = 1 - coef·z^{-1}
    Ecuación en tiempo discreto:
      y[n] = x[n] - coef * x[n-1]
    """
    # Conservamos el primer valor igual que en x
    emphasized = np.empty_like(signal)
    emphasized[0] = signal[0]
    # Para n>=1
    emphasized[1:] = signal[1:] - coef * signal[:-1]
    return emphasized
#--------------------------------------------------------------------------------------------

def enframe_and_window(signal, frame_len=320, hop=128):
    """
    Parte la señal de voz en frames de longitud frame_len con solape hop,
    y aplica ventana de Hamming a cada uno.
    Retorna un array de forma (num_frames, frame_len).
    """
    num_frames = 1 + (len(signal) - frame_len) // hop
    frames = np.zeros((num_frames, frame_len), dtype=np.float32)
    ventana = np.hamming(frame_len)

    for i in range(num_frames):
        start = i * hop
        frame = signal[start:start+frame_len]
        frames[i, :] = frame * ventana

    return frames
#------------------------------------------------------------------------------------------------------------------

# 1) Carpeta donde están tus WAV
data_dir = "/home/rodrigo/Cuantizador Vectorial/audios"

# 2) Etiquetas que grabaste (1–5)
labels = [1, 2, 3, 4, 5]

# 3) Lista donde guardamos (etiqueta, señal, fs)
audios = []

audios_raw = []   # audios despes del trim, pero sin pre-énfasis
audios     = []   # audios despues del trim y pre-énfasis

frames_list = []  

for lbl in labels:
    for idx in range(1, 11):
        fname = f"{lbl}.{idx}.wav"            
        path = os.path.join(data_dir, fname)

        fs, signal = wavfile.read(path)
        if fs != 16000:
            raise ValueError(f"{fname} tiene fs={fs}, debe ser 16000 Hz.")

        # Normalizar si viene en int
        if signal.dtype != np.float32:
            signal = signal.astype(np.float32) / np.iinfo(signal.dtype).max

        # Recortar el silencio inicial del audio
        signal_trim = trim_silence(signal, fs,frame_len=320, hop=128, energy_thresh=1e-5)

        # Aplicar el pre-énfasis
        signal_emph = pre_emphasis(signal, coef=0.95)

        # Enframe + window
        frames = enframe_and_window(signal_emph, frame_len=320, hop=128)

        # Guarda en lista para luego inspeccionar
        frames_list.append(frames)

        # Para ver directamente
        print(f"{lbl}.{idx}.wav → frames.shape = {frames.shape}")

        audios_raw.append((lbl, signal_trim, fs))
        audios.append((lbl, signal_emph, fs))

print(f"Cargados {len(audios)} audios tras recorte de silencio.")

lbl0, sig0, _ = audios[1]
print(f"Duración original ≈{len(sig0)/fs:.3f} s tras recorte.")

# ----------------------------------------------------------------------------------------
# Visualización de la forma de onda (primeros 100 ms)
#¿Qué audios quieres ver? 
pares = [(1, 1),   
         (1, 2)]   

# Prepara la figura con 2 sub-gráficas 
plt.figure(figsize=(8, 6))


for k, (etiq, toma) in enumerate(pares):
    # Índice dentro de la lista 'audios'
    idx_audio = (etiq - 1) * 10 + (toma - 1)

    # Extraemos ambas versiones
    _, sig_raw, fs   = audios_raw[idx_audio]
    _, sig_emph, _   = audios[idx_audio]
    
    
    # Vector de tiempo y recorte a 100 ms
    t     = np.arange(len(sig_emph)) / fs
    n_cut = int(0.1 * fs)    
    
    plt.subplot(len(pares), 1, k + 1)
    plt.plot(t[:n_cut], sig_raw[:n_cut],  lw=1, label="Sin pre-énfasis")
    plt.plot(t[:n_cut], sig_emph[:n_cut], lw=1, alpha=0.7, label="Con pre-énfasis")
    plt.title(f"{etiq}.{toma}.wav - primeros 100 ms")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud (-1 a 1)")
    plt.grid(True)
    plt.legend()

plt.tight_layout()
plt.show()
