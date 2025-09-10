import numpy as np
import librosa
import os
import soundfile as sf
from collections import defaultdict
from scipy.linalg import solve_toeplitz, toeplitz
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
import warnings

# Configuración para evitar warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(all='ignore')

def cargar_audio(ruta_archivo, fs_target=16000):
    """Carga y normaliza un archivo de audio"""
    try:
        señal, fs = sf.read(ruta_archivo)
        if fs != fs_target:
            señal = librosa.resample(señal, orig_sr=fs, target_sr=fs_target)
    except Exception:
        señal, fs = librosa.load(ruta_archivo, sr=fs_target, mono=True)
    
    return señal / np.max(np.abs(señal)), fs

def preenfasis(señal, alpha=0.95):
    """Aplica filtro de preénfasis a la señal"""
    return np.append(señal[0], señal[1:] - alpha * señal[:-1])

def procesar_directorio_audio(directorio_entrada):
    """Procesa todos los archivos .wav en un directorio"""
    muestras = defaultdict(list)
    
    for archivo in sorted(os.listdir(directorio_entrada)):
        if archivo.endswith(".wav") and '.' in archivo:
            try:
                num = int(archivo.split('.')[0])
                if 1 <= num <= 10:
                    señal, _ = cargar_audio(os.path.join(directorio_entrada, archivo))
                    muestras[num].append(preenfasis(señal))
            except (ValueError, IndexError):
                continue
    
    return dict(muestras)

def aplicar_ventana_hamming(señal, frame_size=320, hop_size=128):
    """Aplica ventana de Hamming con solapamiento"""
    return np.array([
        señal[i:i+frame_size] * np.hamming(frame_size)
        for i in range(0, len(señal) - frame_size + 1, hop_size)
    ])

def calcular_lpc(señal, orden=12):
    """Versión robusta del cálculo LPC con manejo de errores"""
    try:
        n = len(señal)
        if n < orden:
            raise ValueError("Señal demasiado corta para el orden LPC")
            
        # Autocorrelación con pequeña constante de regularización
        r = np.zeros(orden + 1)
        for k in range(orden + 1):
            r[k] = np.sum(señal[:n-k] * señal[k:]) + 1e-10  # Regularización
            
        # Resolver con método más estable
        a = np.zeros(orden + 1)
        a[0] = 1.0
        if orden > 0:
            try:
                a[1:] = -solve_toeplitz(r[:-1], r[1:])
            except np.linalg.LinAlgError:
                # Fallback a pseudoinversa si hay problemas numéricos
                R = toeplitz(r[:-1])
                a[1:] = -np.linalg.pinv(R) @ r[1:]
        
        return a
    except Exception as e:
        print(f"Error en cálculo LPC: {str(e)}")
        return np.concatenate([[1.0], np.zeros(orden)])

def extraer_lpc(frames, orden=12):
    """Extrae coeficientes LPC para cada frame"""
    return np.array([calcular_lpc(frame, orden) for frame in frames])

def distancia_itakura_saito(lpc1, lpc2, eps=1e-10):
    """Versión optimizada y numéricamente estable"""
    # Calcular autocorrelaciones (más eficiente)
    r1 = np.fft.irfft(np.abs(np.fft.rfft(lpc1))**2)[:len(lpc1)] + eps
    r2 = np.fft.irfft(np.abs(np.fft.rfft(lpc2))**2)[:len(lpc2)] + eps
    
    # Cálculo seguro
    ratio = r1 / r2
    return np.sum(ratio - np.log(ratio + eps) - len(r1))

def crear_codebook(lpc_features, n_clusters=8):
    """
    Versión corregida para crear codebooks con distancia personalizada
    """
    # 1. Primero agrupamos con K-means estándar
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    kmeans.fit(lpc_features)
    
    # 2. Recalculamos centroides usando nuestra métrica personalizada
    new_centroids = []
    for i in range(n_clusters):
        # Seleccionar puntos asignados a este cluster
        cluster_points = lpc_features[kmeans.labels_ == i]
        
        if len(cluster_points) > 0:
            # Calcular el punto más central según nuestra métrica
            distancias = np.zeros(len(cluster_points))
            for j in range(len(cluster_points)):
                distancias[j] = np.sum([distancia_itakura_saito(cluster_points[j], x) 
                                  for x in cluster_points])
            
            new_centroids.append(cluster_points[np.argmin(distancias)])
        else:
            new_centroids.append(kmeans.cluster_centers_[i])
    
    # Actualizar los centroides
    kmeans.cluster_centers_ = np.array(new_centroids)
    return kmeans