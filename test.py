import os
import numpy as np
from scipy.io import wavfile
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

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
    Recorta el silencio inicial y final de una señal:
    - Calcula energía por frame.
    - Encuentra el primer y último frame cuya energía supera un threshold relativo.
    - Devuelve signal[start_sample:end_sample].
    """
    # 1) Calcula energía por frame
    energies = []
    for start in range(0, len(signal) - frame_len, hop):
        frame = signal[start:start + frame_len]
        energies.append(np.sum(frame**2))
    energies = np.array(energies)

    # 2) Umbral dinámico relativo al pico de energía
    if energies.size == 0:
        return np.array([], dtype=signal.dtype)
    thresh = energy_thresh * np.max(energies)

    # 3) Encuentra índices de frames "voiced"
    voiced = np.where(energies > thresh)[0]
    if voiced.size == 0:
        return np.array([], dtype=signal.dtype)

    # 4) Calcula muestras inicial y final
    start_frame = voiced[0]
    end_frame   = voiced[-1]
    start_sample = start_frame * hop
    end_sample   = min(len(signal), end_frame * hop + frame_len)

    return signal[start_sample:end_sample]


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
    Detecta el inicio y fin de voz en una señal pre-énfasis:
    - Calcula energía por frame.
    - Usa umbral dinámico para encontrar el primer y último frame con energía.
    - Devuelve (sample_start, sample_end).
    """
    # 1) Calcula energía por frame
    energies = []
    for start in range(0, len(signal) - frame_len, hop):
        frame = signal[start:start + frame_len]
        energies.append(np.sum(frame**2))
    energies = np.array(energies)

    # 2) Umbral dinámico
    if energies.size == 0:
        return 0, len(signal)
    thresh = energy_thresh * np.max(energies)

    # 3) Encuentra frames con voz
    voiced = np.where(energies > thresh)[0]
    if voiced.size == 0:
        return 0, len(signal)

    # 4) Muestras de inicio y fin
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
    Levinson Durbin recursion:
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
    Para cada frame en frames (shape: num_frames x frame_len),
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

def lpc_to_lsf(a):
    """
    Convierte un vector de coeficientes LPC `a` (longitud p+1, con a[0]=1)
    en un vector LSF de longitud p.
    """
    p = len(a) - 1
    A = np.array(a, dtype=np.float64)

    # Zero–pad para grado p+1
    A_pad = np.concatenate((A, [0]))   
    A_rev_p = A_pad[::-1]             

    # Polinomios P y Q
    P = A_pad + A_rev_p
    Q = A_pad - A_rev_p

    # Raíces en el unit circle (imag ≥ 0)
    #thresh = 1e-2
    rP = np.roots(P)
    rQ = np.roots(Q)

    angP = np.angle(rP[rP.imag >= 0])
    angQ = np.angle(rQ[rQ.imag >= 0])    
    #angP = np.angle(rP[(np.abs(np.abs(rP) - 1) < thresh) & (rP.imag >= 0)])
    #angQ = np.angle(rQ[(np.abs(np.abs(rQ) - 1) < thresh) & (rQ.imag >= 0)])

    # Aquí definimos lsf_all para luego cortar a p elementos
    lsf_all = np.sort(np.hstack((angP, angQ)))
    lsf = lsf_all[:p]
    return lsf

#------------------------------------------------------------------------------------------

# Carpeta donde están WAV
data_dir = r"C:\Users\oflos\Documents\Pro 8\Esquivel\audios"

labels = list(range(1, 11))

# 3) Lista donde guardamos (etiqueta, señal, fs)
audios = []

audios_raw = []   # audios despes del trim, pero sin pre-énfasis

frames_list = []  

lpc_list = []   # lista de tuplas (etiqueta, LPC-matrix)

lsf_list = []  

for lbl in labels:
    for idx in range(1, 16):
        fname = f"{lbl}.{idx}.wav"            
        path = os.path.join(data_dir, fname)

        fs, signal = wavfile.read(path)
        if fs != 16000:
            raise ValueError(f"{fname} tiene fs={fs}, debe ser 16000 Hz.")

        # Normalizar si viene en int
        if signal.dtype != np.float32:
            signal = signal.astype(np.float32) / np.iinfo(signal.dtype).max

        # Recortar el silencio inicial del audio
        signal_trim = trim_silence(signal, fs, 320, 128, 1e-5)

        # Aplicar el pre-énfasis
        signal_emph = pre_emphasis(signal_trim, coef=0.95)

        # Guardamos la versión “completa” tras pre-énfasis para visualizar endpoints
        signal_emph_full = signal_emph.copy()

        s0, s1 = detect_endpoints(signal_emph, fs,frame_len=320, hop=128, energy_thresh=1e-5)
        signal_cut = signal_emph[s0:s1]

        # Enframe + window
        frames = enframe_and_window(signal_cut, frame_len=320, hop=128)
        frames_list.append(frames)


        lpc_matrix = compute_lpc_frames(frames, order=12)
        lpc_list.append((lbl, lpc_matrix))
        

        lsf_matrix = np.array([lpc_to_lsf(a) for a in lpc_matrix])  # (num_frames, 12)
        lsf_list.append((lbl, lsf_matrix))        


        audios_raw.append((lbl, signal_cut, fs))
        audios.append((lbl, signal_cut, fs))  # aquí audio pre-énfasis ya segmentado


print(f"Cargados {len(audios)} audios tras recorte + pre-énfasis.")  
# Si quieres ver la forma de los últimos frames procesados:
print("Ejemplo de frames shape del último audio:", frames.shape)
print("Ejemplo de LPC para 1.1.wav:", lpc_list[0][1].shape)

# Tomamos los primeros 5 vectores LPC de 1.1.wav
label1, lpc_mat = lpc_list[0]
test_lpcs = lpc_mat[:5]

# Convertimos cada vector LPC a LSF
lsf_mat = np.array([lpc_to_lsf(a) for a in test_lpcs])
print("LSF shape (5 primeros frames):", lsf_mat.shape)  # debe ser (5,12)

print("Ejemplo de LSF para 1.1.wav:", lsf_list[0][1].shape)  # debe ser (num_frames, 12)

M = 16                     # tamaño de cada codebook
codebooks_lsf = {}             # dígito → centroides (32×12)

for d in labels:
    all_lsf_d = np.vstack([mat for lbl, mat in lsf_list if lbl == d])
    kmeans = KMeans(n_clusters=M, random_state=0).fit(all_lsf_d)
    codebooks_lsf[d] = kmeans.cluster_centers_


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

#-----------------------------------------------------------------------------------------

# Carpeta con los audios de prueba
# ——— Fase de test usando audios 6–10 de la misma carpeta ———
y_true, y_pred = [], []

for d in labels:
    for idx in range(6, 11):               # de 6 a 10 ==> test
        fname = f"{d}.{idx}.wav"
        path  = os.path.join(data_dir, fname)

        fs, sig = wavfile.read(path)
        sig = sig.astype(np.float32) / np.iinfo(sig.dtype).max

        # Mismo pipeline que en entrenamiento
        sig = trim_silence(sig, fs, 320, 128, 1e-5)
        sig = pre_emphasis(sig, coef=0.95)
        s0, s1 = detect_endpoints(sig, fs, 320, 128, 1e-5)
        sig = sig[s0:s1]
        frames  = enframe_and_window(sig, 320, 128)
        lpc_mat = compute_lpc_frames(frames, order=12)
        lsf_mat = np.array([lpc_to_lsf(a) for a in lpc_mat])

        # Clasificación por mínimo error VQ
        dist_tot = {}
        for digit, cb in codebooks_lsf.items():
            # para cada frame, mínima distancia al centroide más cercano
            d_i = np.min(
                np.linalg.norm(lsf_mat[:, None, :] - cb[None, :, :], axis=2),
                axis=1
            )
            dist_tot[digit] = np.sum(d_i)
        pred = min(dist_tot, key=dist_tot.get)

        y_true.append(d)
        y_pred.append(pred)

# Matriz de confusión
from sklearn.metrics import confusion_matrix, classification_report
cm = confusion_matrix(y_true, y_pred, labels=labels)
print("Matriz de confusión (filas=real, cols=pred):\n", cm)
print("\nReporte de clasificación:\n",classification_report(y_true, y_pred, labels=labels))

