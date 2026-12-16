# Superresolución de imágenes ×4 con PyTorch

Al ampliar una imagen pequeña, los bordes pueden verse borrosos y las texturas perder definición. En este proyecto reconstruimos parches RGB de 256 × 256 píxeles a partir de entradas de 64 × 64. Queremos saber cuánto mejora la reconstrucción al usar una red neuronal y qué coste tiene esa mejora en tiempo y memoria.

## Datos y modelos

Partimos de imágenes de alta resolución de DIV2K. Reducimos cada recorte mediante interpolación bicúbica para crear la entrada de baja resolución y conservamos el original para evaluar la reconstrucción. Separamos las imágenes de entrenamiento, validación y prueba antes de extraer los parches. [Conjunto de datos DIV2K](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

Usamos la interpolación bicúbica como referencia y la comparamos con SRCNN, EDSR-small y EDSR-medium. Para EDSR-medium repetimos el entrenamiento en precisión mixta (AMP) y en FP32 con la misma arquitectura. Evaluamos la reconstrucción con MSE, PSNR y SSIM.

## Rendimiento del entrenamiento y la inferencia

Antes de entrenar los modelos, medimos cuánto tarda una época de EDSR-small con distintos números de procesos de carga del `DataLoader`. Estos procesos preparan los lotes que recibe la GPU. Elegimos la configuración con mayor promedio de parches por segundo entre las que completan los tres ensayos y la usamos para entrenar todos los modelos.

Durante el entrenamiento registramos el tiempo y el pico de memoria de la GPU. En inferencia comparamos la latencia en CPU y GPU, y medimos la latencia en GPU tanto con la entrada ya disponible en el dispositivo como incluyendo las transferencias de ida y vuelta. También estudiamos cómo cambia el rendimiento al variar el tamaño del lote y la resolución de entrada.

## Resultados principales

Con EDSR-small, el tiempo medio por época bajó de 84,51 s con dos procesos a 19,78 s con 24. Las configuraciones de 20 a 28 procesos obtuvieron rendimientos similares.

| Método | PSNR (dB) | SSIM | GPU (ms por parche) |
|---|---:|---:|---:|
| Bicúbica | 28,328 | 0,7440 | 0,556 |
| SRCNN | 28,534 | 0,7586 | 1,549 |
| EDSR-small | 28,673 | 0,7651 | 1,055 |
| EDSR-medium (AMP) | 29,050 | 0,7786 | 2,794 |
| EDSR-medium (FP32) | 29,006 | 0,7790 | 2,915 |

Medimos la calidad en 50 imágenes de prueba interna y la latencia en FP32 con un parche de entrada de 64 × 64 ya en la GPU. Las etiquetas AMP y FP32 indican la precisión utilizada durante el entrenamiento.

## Entorno de ejecución

El equipo utilizado dispone de 32 procesadores lógicos y una NVIDIA GeForce RTX 4070 Laptop de 8 GiB. La versión de PyTorch registrada en el notebook es `2.9.1+cu126`, con CUDA 12.6. El entrenamiento requiere una compilación de PyTorch compatible con CUDA.

## Archivos y resultados

| Archivo | Contenido |
|---|---|
| [Superresolucion_proyecto.ipynb](Superresolucion_proyecto.ipynb) | Experimentos, tablas, gráficas y comparación de las reconstrucciones. |
| [dataset.py](dataset.py) | Lectura de imágenes, extracción de parches y preparación de las parejas de baja y alta resolución. |
| [requirements.txt](requirements.txt) | Dependencias del notebook. El entrenamiento utiliza PyTorch con CUDA. |
| `.gitignore` | Exclusiones de Git para los datos, los resultados y los archivos temporales. |

Las imágenes de DIV2K se organizan en `data/DIV2K_train_HR/` y `data/DIV2K_valid_HR/`. Cada ejecución guarda sus métricas, figuras y perfiles en una carpeta independiente de `results/`. Los pesos de los modelos se conservan en la subcarpeta `pesos/` de esa misma ejecución.
