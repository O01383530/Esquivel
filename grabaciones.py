import sounddevice as sd
from scipy.io.wavfile import write
import os

fs = 16000  # Frecuencia de muestreo
duration = 2  # Duración de cada grabación en segundos

palabras = ['uno', 'dos', 'tres', 'cuatro', 'cinco', 'seis', 'siete', 'ocho', 'nueve', 'diez']
output_dir = "grabaciones"
os.makedirs(output_dir, exist_ok=True)

for palabra in palabras:
    for i in range(15):
        print(f"Graba: {palabra} ({i+1}/15)")
        audio = sd.rec(int(fs * duration), samplerate=fs, channels=1, dtype='int16')
        sd.wait()
        write(f"{output_dir}/{palabra}_{i+1}.wav", fs, audio)
