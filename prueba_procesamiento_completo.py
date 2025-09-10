# prueba_procesamiento_completo.py (con más diagnósticos)
from procesamiento_voz import (
    cargar_audio,
    preenfasis,
    detectar_inicio_final,
    aplicar_ventana_hamming,
    extraer_lpc
)
import matplotlib.pyplot as plt
import os
import numpy as np

# Configuración
DIR_AUDIOS = r"C:\Users\oflos\Documents\Pro 8\Esquivel\audios"
ARCHIVO_PRUEBA = os.path.join(DIR_AUDIOS, "1.1.wav")  # Cambiar si necesario

def graficar_deteccion_voz(señal, inicio, final, fs=16000):
    """Función auxiliar para visualizar la detección"""
    plt.figure(figsize=(12, 8))
    
    # Señal completa
    plt.subplot(2, 1, 1)
    plt.plot(np.arange(len(señal))/fs, señal)
    plt.axvline(x=inicio/fs, color='r', linestyle='--', label='Inicio')
    plt.axvline(x=final/fs, color='g', linestyle='--', label='Final')
    plt.title("Señal completa con detección de voz activa")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud")
    plt.legend()
    
    # Zoom al segmento de voz
    plt.subplot(2, 1, 2)
    segmento = señal[max(0,inicio-1000):min(len(señal),final+1000)]
    tiempo_segmento = np.arange(len(segmento))/fs + max(0,inicio-1000)/fs
    plt.plot(tiempo_segmento, segmento)
    plt.axvline(x=inicio/fs, color='r', linestyle='--')
    plt.axvline(x=final/fs, color='g', linestyle='--')
    plt.title("Segmento de voz activa (zoom)")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud")
    
    plt.tight_layout()
    plt.show()

# Procesar un archivo de ejemplo
try:
    print(f"Procesando archivo: {ARCHIVO_PRUEBA}")
    
    # 1. Cargar y preénfasis
    señal, fs = cargar_audio(ARCHIVO_PRUEBA)
    señal_pre = preenfasis(señal)
    print(f"- Duración original: {len(señal)/fs:.2f}s ({len(señal)} muestras)")
    
    # 2. Detección de voz activa
    inicio, final = detectar_inicio_final(señal_pre, fs)
    print(f"- Voz activa detectada: muestras {inicio}-{final} ({(final-inicio)/fs:.2f}s)")
    
    # Visualizar detección
    graficar_deteccion_voz(señal_pre, inicio, final, fs)
    
    # 3. Ventana de Hamming
    señal_recortada = señal_pre[inicio:final]
    frames = aplicar_ventana_hamming(señal_recortada)
    print(f"- Número de frames: {len(frames)}")
    
    # 4. Extracción LPC
    lpc_coeffs = extraer_lpc(frames)
    print(f"- Coeficientes LPC por frame: {lpc_coeffs.shape[1]}")
    
    # Visualizar algunos coeficientes LPC
    plt.figure(figsize=(10, 4))
    for i in range(min(3, len(lpc_coeffs))):  # Primeros 3 frames
        plt.plot(lpc_coeffs[i], label=f"Frame {i+1}")
    plt.title("Coeficientes LPC (primeros frames)")
    plt.xlabel("Índice del coeficiente")
    plt.ylabel("Valor")
    plt.legend()
    plt.show()

except Exception as e:
    print(f"\nError durante el procesamiento:")
    print(f"Tipo: {type(e).__name__}")
    print(f"Mensaje: {str(e)}")
    
    # Información adicional para diagnóstico
    if 'señal' in locals():
        print(f"\nInformación de la señal:")
        print(f"- Tipo: {type(señal)}")
        print(f"- Forma: {señal.shape if hasattr(señal, 'shape') else 'N/A'}")
        print(f"- Longitud: {len(señal)} muestras")
    
    raise