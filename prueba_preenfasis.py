# prueba_preenfasis.py (versión corregida)
from procesamiento_voz import cargar_audio, preenfasis, procesar_directorio_audio
import matplotlib.pyplot as plt
import os

# Configuración
DIR_AUDIOS = r"C:\Users\oflos\Documents\Pro 8\Esquivel\audios"

# Procesar todo el directorio
try:
    muestras = procesar_directorio_audio(DIR_AUDIOS)
    
    # Verificar estructura de datos
    print("Estructura de muestras procesadas:")
    for num in sorted(muestras.keys()):
        print(f"Número {num}: {len(muestras[num])} muestras")
    
    # Visualización
    if muestras:
        plt.figure(figsize=(15, 10))
        numeros_mostrados = sorted(muestras.keys())
        
        for idx, num in enumerate(numeros_mostrados):
            if len(muestras[num]) > 0:
                # Cargar original para comparación
                primer_archivo = f"{num}.1.wav"
                señal_original, fs = cargar_audio(os.path.join(DIR_AUDIOS, primer_archivo))
                señal_pre = muestras[num][0]  # Primera muestra ya procesada
                
                plt.subplot(len(numeros_mostrados), 2, 2*idx+1)
                plt.plot(señal_original)
                plt.title(f"Original {primer_archivo}")
                plt.ylim(-1, 1)
                
                plt.subplot(len(numeros_mostrados), 2, 2*idx+2)
                plt.plot(señal_pre)
                plt.title(f"Preénfasis {primer_archivo}")
                plt.ylim(-1, 1)
        
        plt.tight_layout()
        plt.show()
    else:
        print("No se encontraron muestras válidas para procesar.")

except Exception as e:
    print(f"Error durante el procesamiento: {str(e)}")
    raise

