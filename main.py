from procesamiento_voz import *
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import os
os.environ['OMP_NUM_THREADS'] = '1'  # Esto resuelve el memory leak
os.environ['MKL_NUM_THREADS'] = '1'  # Evita problemas con Intel MKL

def evaluar_modelo(codebooks, test_samples):
    """Versión optimizada de evaluación"""
    y_true, y_pred = [], []
    
    for true_num, muestras in test_samples.items():
        print(f"Evaluando número {true_num}:", end=" ")
        for i, señal in enumerate(muestras, 1):
            print(f"{i}", end="...", flush=True)
            
            frames = aplicar_ventana_hamming(señal)
            lpc_test = extraer_lpc(frames)
            
            # Pre-calcular centroides para eficiencia
            centroides = {num: model.cluster_centers_ for num, model in codebooks.items()}
            
            # Evaluación optimizada
            distancias = []
            for num, centers in centroides.items():
                dist = np.mean([np.min([distancia_itakura_saito(vec, c) for c in centers]) 
                              for vec in lpc_test])
                distancias.append((num, dist))
            
            y_true.append(true_num)
            y_pred.append(min(distancias, key=lambda x: x[1])[0])
        print()  # Nueva línea para siguiente número
    
    return y_true, y_pred

def main():
    # Configuración de paralelismo (para evitar warnings de KMeans)
    import os
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    
    # Configuración de rutas
    RUTA_AUDIOS = r"C:\Users\oflos\Documents\Pro 8\Esquivel\audios"
    
    try:
        # 1. Cargar y procesar audios
        print("Cargando archivos de audio...")
        muestras = procesar_directorio_audio(RUTA_AUDIOS)
        
        # Verificar que se cargaron datos
        if not muestras:
            raise ValueError("No se encontraron archivos de audio válidos")
        
        # 2. Dividir datos
        train = {num: muestras[num][:10] for num in muestras}
        test = {num: muestras[num][10:] for num in muestras}
        
        # 3. Entrenar codebooks
        codebooks = {}
        for num in sorted(train.keys()):
            print(f"\nProcesando número {num}:")
            
            # Procesar todas las señales de entrenamiento para este número
            lpc_features = []
            for señal in train[num]:
                frames = aplicar_ventana_hamming(señal)
                lpc_features.extend(extraer_lpc(frames))
            
            lpc_features = np.array(lpc_features)
            print(f"Total frames: {len(lpc_features)}")
            
            # Solo crear codebook si hay suficientes frames
            if len(lpc_features) > 0:
                codebooks[num] = crear_codebook(lpc_features)
            else:
                print(f"Advertencia: No hay frames para el número {num}")
        
        # 4. Evaluar modelo (versión optimizada)
        print("\nEvaluando modelo...")
        y_true = []
        y_pred = []
        
        for true_num in sorted(test.keys()):
            print(f"Evaluando número {true_num}:", end=" ")
            
            for i, señal in enumerate(test[true_num], 1):
                print(f"{i}", end="...", flush=True)
                
                frames = aplicar_ventana_hamming(señal)
                lpc_test = extraer_lpc(frames)
                
                # Calcular distancia a cada codebook
                distancias = []
                for num, model in codebooks.items():
                    if hasattr(model, 'cluster_centers_'):
                        # Versión optimizada del cálculo de distancia
                        dist = np.mean([
                            np.min([distancia_itakura_saito(vec, centroide) 
                            for centroide in model.cluster_centers_]
                        ) for vec in lpc_test])
                        distancias.append((num, dist))
                
                if distancias:  # Solo si hay codebooks válidos
                    y_true.append(true_num)
                    y_pred.append(min(distancias, key=lambda x: x[1])[0])
            
            print()  # Nueva línea para el siguiente número
        
        # 5. Generar y mostrar resultados
        if y_true and y_pred:
            cm = confusion_matrix(y_true, y_pred, labels=list(sorted(codebooks.keys())))
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=sorted(codebooks.keys()),
                       yticklabels=sorted(codebooks.keys()))
            plt.xlabel('Predicho')
            plt.ylabel('Real')
            plt.title('Matriz de Confusión')
            plt.show()
        else:
            print("\nNo se pudo evaluar - falta data válida")
        
    except Exception as e:
        print(f"\nError en el proceso principal: {str(e)}")
        raise

if __name__ == "__main__":
    main()