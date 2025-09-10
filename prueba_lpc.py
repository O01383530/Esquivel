import numpy as np
from scipy import signal 
import matplotlib.pyplot as plt
from procesamiento_voz import extraer_lpc

# Configuración
fs = 16000  # Frecuencia de muestreo
duración = 0.02  # 20ms
muestras = int(fs * duración)

# 1. Crear señal de prueba más realista (voz sintética)
t = np.arange(muestras)/fs
frec_fundamental = 120  # Frecuencia fundamental típica de voz
señal_voz = np.sin(2*np.pi*frec_fundamental*t) * (1 + 0.5*np.sin(2*np.pi*5*t))
señal_voz += 0.1*np.random.randn(muestras)  # Ruido

# 2. Aplicar ventana de Hamming
ventana = np.hamming(muestras)
señal_ventaneada = señal_voz * ventana

# 3. Calcular LPC
try:
    print("Probando cálculo LPC con señal de voz sintética...")
    lpc_coeffs = extraer_lpc([señal_ventaneada])  # Lista de un frame
    
    print("\nResultados:")
    print(f"- Orden LPC: {len(lpc_coeffs[0])-1}")
    print(f"- Primeros coeficientes: {lpc_coeffs[0][:5]}")
    
    # 4. Visualización
    plt.figure(figsize=(12, 6))
    
    # Señal original
    plt.subplot(2, 1, 1)
    plt.plot(t, señal_voz)
    plt.title("Señal de voz sintética original")
    plt.xlabel("Tiempo (s)")
    
    # Respuesta en frecuencia
    plt.subplot(2, 1, 2)
    w, h = signal.freqz(1, lpc_coeffs[0], worN=2000)
    plt.plot(w/np.pi*(fs/2), 20*np.log10(np.abs(h)))
    plt.title("Respuesta en frecuencia del filtro LPC")
    plt.xlabel("Frecuencia (Hz)")
    plt.ylabel("Amplitud (dB)")
    
    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f"\nError inesperado: {type(e).__name__}: {str(e)}")
    raise