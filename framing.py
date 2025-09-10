import os
import numpy as np
from scipy.io import wavfile
from sklearn.cluster import KMeans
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

Despues pasamos a la implementaciond e la funcion de pre-emphasis que aplica un filtro pre-énfasis. 
Esto analisa el audio y realza los componentes de alta frecuencia (sonidos como "s" "t" y la "f"), mismos que normalmentes estan en menores amplitudes.
El espectro de la voz decae aproximadamente 6 dB/octava. 
Con pre-énfasis “aplanamos” el espectro para que los algoritmos posteriores (LPC, ventanas, detección de segmentos) tengan más información útil en bandas altas.

Luego pasamos a la parte del framing. Como la voz no es estacionaria (sus caracteristicas cambian: tono, volumen, sonido etc)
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

def detect_endpoints(signal, fs, frame_len=320, hop=128, energy_thresh=1e-5):
    """
    Detecta el primer y último frame con energía > umbral.
    Devuelve (sample_start, sample_end) en muestras.
    """
    energies = []
    for start in range(0, len(signal)-frame_len, hop):
        frame = signal[start:start+frame_len]
        energies.append(np.sum(frame**2))
    energies = np.array(energies)

    # Índices de frames donde hay voz
    voiced = np.where(energies > energy_thresh)[0]
    if voiced.size == 0:
        # No se detecta voz: devolvemos todo
        return 0, len(signal)

    i_start = voiced[0]
    i_end   = voiced[-1]

    sample_start = i_start * hop
    sample_end   = min(len(signal), i_end * hop + frame_len)
    return sample_start, sample_end
#-----------------------------------------------------------------------------------------

def autocorr(x, order):
    """
    Calcula r[k] = sum_n x[n] x[n-k], para k=0..order
    """
    # full correlación
    r = np.correlate(x, x, mode='full')
    mid = len(r)//2
    return r[mid:mid+order+1]


def levinson_durbin(r, order):
    """
    Levinson–Durbin recursion:
      r: autocorr[0..order]
      devuelve a[0..order], error e
      con a[0]=1
    """
    a = np.zeros(order+1, dtype=np.float32)
    e = r[0]
    a[0] = 1.0

    for i in range(1, order+1):
        acc = np.dot(a[:i], r[i:0:-1])
        k = (r[i] - acc) / e
        a_prev = a.copy()
        a[i] = k
        a[1:i] = a_prev[1:i] - k * a_prev[i-1:0:-1]
        e *= (1.0 - k*k)
    return a, e


def compute_lpc_frames(frames, order=12):
    """
    Para cada frame en frames (shape: num_frames × frame_len),
    calcula coeficientes LPC de orden `order`.
    Devuelve array shape (num_frames, order+1).
    """
    lpc_all = []
    for frame in frames:
        # 1) autocorr
        r = autocorr(frame, order)
        # 2) Levinson–Durbin
        a, _ = levinson_durbin(r, order)
        lpc_all.append(a)
    return np.array(lpc_all, dtype=np.float32)

#------------------------------------------------------------------------------------------

# 1) Carpeta donde están tus WAV
data_dir = "/home/rodrigo/Cuantizador Vectorial/audios"

# 2) Etiquetas que grabaste (1–5)
labels = [1, 2, 3, 4, 5]

# 3) Lista donde guardamos (etiqueta, señal, fs)
audios = []

audios_raw = []   # audios despes del trim, pero sin pre-énfasis

frames_list = []  

lsf_list = []  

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

        # Guardamos la versión “completa” tras pre-énfasis para visualizar endpoints
        signal_emph_full = signal_emph.copy()

        s0, s1 = detect_endpoints(signal_emph_full, fs,frame_len=320, hop=128, energy_thresh=1e-5)
        signal_cut = signal_emph_full[s0:s1]

        # Enframe + window
        frames = enframe_and_window(signal_cut, frame_len=320, hop=128)

        audios_raw.append((lbl, signal_cut, fs))
        audios.append((lbl, signal_cut, fs))  # aquí audio pre-énfasis ya segmentado
        frames_list.append(frames)   


print(f"Cargados {len(audios)} audios tras recorte + pre-énfasis.")  
# Si quieres ver la forma de los últimos frames procesados:
print("Ejemplo de frames shape del último audio:", frames.shape)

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

#-----------------------------------------------------------------------------------------

# Extraemos el primer audio pre-énfasis “full”
_, sig_emph_full, fs0 = audios[0]
# Obtenemos sus endpoints
s0, s1 = detect_endpoints(sig_emph_full, fs0, frame_len=320, hop=128)

# Graficamos
t_full = np.arange(len(sig_emph_full)) / fs0
plt.figure(figsize=(8,2))
plt.plot(t_full, sig_emph_full, label="Señal pre-énfasis")
plt.axvline(s0/fs0, color='g', linestyle='--', label="Inicio detectado")
plt.axvline(s1/fs0, color='r', linestyle='--', label="Fin detectado")
plt.legend()
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud")
plt.grid(True)
plt.tight_layout()
plt.show()



#-----------------------------------------------------------------------------------------

# ——— Demo: comparar un frame con y sin ventana ———
fs = 16000

# 1) Selecciona el primer audio y su lista de frames
example_frames = frames_list[0]   # frames del audio 1.1.wav
frame_idx      = 5
frame_win      = example_frames[frame_idx]

# 2) Recupera el frame limpio (sin ventana) desde la señal pre-énfasis
#    Para ello, necesitamos la señal de audio con pre-énfasis:
_, sig_emph_full, _ = audios[0]   # versión completa de 1.1.wav
start = frame_idx * 128
raw_frame = sig_emph_full[start:start+320]

# 3) Tiempo dentro del frame en milisegundos
t_frame = (np.arange(320) / fs) * 1000

plt.figure(figsize=(6,3))
plt.plot(t_frame, raw_frame, label="Frame sin ventana")
plt.plot(t_frame, frame_win, label="Frame con Hamming", alpha=0.7)
plt.title(f"Frame {frame_idx} de 1.1.wav")
plt.xlabel("Tiempo dentro del frame (ms)")
plt.ylabel("Amplitud")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()