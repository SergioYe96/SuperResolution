# SuperResolution — APMD (UPM)

Superresolución RGB ×4 con bicúbica, SRCNN y EDSR configurable. El objetivo es estudiar calidad de reconstrucción, rendimiento y memoria de GPU. Implementación inicial de una práctica universitaria, no informe final.

## Enunciado y adaptación

La página 18 de `ejercicioAceleradores.pdf` permite proyectos alternativos con carga GPU sustancial y métricas rigurosas. La página 17 pondera para histopatología calidad 65 %, rigor 20 % y profiling/aceleración 15 %. Se propone trasladar esa prioridad a métricas pareadas de superresolución (MSE, PSNR, SSIM), checkpoints, galería comparativa e informe de 4–6 páginas. La cantidad de parches y métricas FID/Manifold/DCR del caso histológico no se presentan como requisitos específicos de superresolución.

Conexión con los apuntes: tema 2 (localidad de memoria y optimización Python), tema 3 (SIMD y paralelismo de datos), tema 4 (DataLoader como ejemplo explícito de multiprocessing, fork/join y sincronización; diferencias Windows/Linux), tema 5 (CUDA, SM, latencia, memoria, FP16/FP32). MPI, Spark, OpenMP y C no aportan ventajas claras para este planteamiento de una GPU. AMP y las arquitecturas se introducen como técnicas propias del proyecto.

## Estructura

```text
SuperResolution/
├── SuperResolution.ipynb
├── dataset.py                 # Clase Dataset importable en Windows (spawn)
├── README.md
├── requirements.txt
├── .gitignore
├── data/
├── checkpoints/
└── results/
```

## Ejecutar en VS Code (Windows)

Abre la carpeta `SuperResolution` en VS Code. En la terminal PowerShell, desde esa carpeta:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Instala las extensiones Python y Jupyter de VS Code y selecciona `.venv` como kernel. Si tienes GPU NVIDIA, instala la versión CUDA de PyTorch indicada en https://pytorch.org/get-started/locally/ para tu equipo (en lugar de confiar en que pip elija el wheel correcto). Comprueba `torch.cuda.is_available()` y `nvidia-smi`. Si no tienes GPU NVIDIA compatible, usa Colab para el entrenamiento definitivo.

## Datos

DEBUG funciona sin descargar DIV2K: utiliza seis imágenes de ejemplo de scikit-image, cuatro para entrenamiento, una para validación y una para prueba. Es solo un test de funcionamiento; los modelos no tienen tiempo suficiente para aprender.

Para el experimento definitivo, descarga las imágenes HR de entrenamiento y validación de la página oficial https://data.vision.ee.ethz.ch/cvl/DIV2K/ y extrae ambos ZIP con esta estructura:

```text
data/DIV2K_train_HR/0001.png ... 0800.png
data/DIV2K_valid_HR/0801.png ... 0900.png
```

El dataset está disponible para investigación académica; los derechos de autor pertenecen a los propietarios originales. No subir las imágenes originales a GitHub ni redistribuirlas indiscriminadamente. Las 800 imágenes de train se usan para entrenar; 50 imágenes de validación oficial se reservan para seleccionar checkpoints y las otras 50 para test interno. Los patches de test son deterministas.

## Colab / entrenamiento definitivo

Clona el repositorio privado usando tu método autorizado (no pegues tokens en el notebook ni los guardes en Git). Alternativamente sube los archivos del ZIP y descomprímelos. Activa un entorno GPU, sitúa el directorio de trabajo en la raíz y prepara DIV2K. Las rutas pueden apuntar a almacenamiento persistente, pero conviene copiar los datos a disco local del runtime para evitar medir la latencia de Drive. Conserva checkpoints y resultados antes de cerrar la sesión.

1. Ejecuta primero todas las celdas con `DEBUG=True`.
2. Comprueba hardware y ajusta `BATCH`, `WORKERS` y `EPOCHS` en la celda inicial. `DEBUG=False` requiere CUDA y todos los datos.
3. Configuración inicial: 20 épocas, 4 patches por imagen y época, batch 4; 3.200 patches/época, 64.000 por arquitectura (configuración propuesta, no ejecutada). Entrenar SRCNN, EDSR-small, EDSR-medium y EDSR-medium-FP32 desde cero; EDSR-large opcional. Si el presupuesto no basta, ajustar con justificación antes de comparar; verificar curvas de validación y ampliar entrenamiento si no converge. Si hay OOM, reducir batch para todas las comparaciones de entrenamiento.
4. Cada ejecución crea una carpeta independiente en `results/` y `checkpoints/`. La memoria se expresa en GiB. La comparación CPU/GPU se realiza en FP32; AMP se compara durante entrenamiento. Los tiempos de época incluyen preparación de datos y arranque de workers, no validación. La primera época se distingue de las posteriores.
5. Revisar resultados reales y redactar el informe final de 4–6 páginas (introducción, metodología, resultados con tabla multiaxial, discusión, conclusiones, referencias). No entregar las métricas DEBUG como resultados finales. Para un trabajo riguroso, repetir entrenamientos con más semillas si el presupuesto lo permite y documentar las limitaciones.

## GitHub privado

Desde la carpeta del proyecto, si ya tienes Git y GitHub CLI instalados y autenticados en la cuenta correcta:

```powershell
git init -b main
git add .
git commit -m "Inicializa proyecto de superresolucion y protocolo experimental"
gh auth login
gh repo create SuperResolution --private --source=. --remote=origin --push
```

Si no tienes `gh`, se puede instalar con `winget install --id GitHub.cli` y reabrir la terminal, o usar la opción de VS Code **Publish to GitHub** y seleccionar repositorio privado. No incluyas credenciales, datos originales ni checkpoints grandes en Git; compartir los pesos definitivos mediante un enlace autorizado.

## Estado de verificación

El notebook se ha ejecutado en modo DEBUG en CPU (Linux, PyTorch 2.10.0+cpu). Se han comprobado las dimensiones de salida, la equivalencia MSE, entrenamiento desde cero de tres redes, validación, evaluación, benchmarks CPU y guardado de resultados. La prueba no acredita calidad ni carga GPU. Pendientes: DIV2K real, GPU, AMP, profiling, escalabilidad, multiprocessing en el entorno de ejecución definitivo, resultados finales e informe. El hardware del ordenador del estudiante no se ha inspeccionado.

## Referencias

- Dong et al. (2016), *Image Super-Resolution Using Deep Convolutional Networks*, https://arxiv.org/abs/1501.00092
- Lim et al. (2017), *Enhanced Deep Residual Networks for Single Image Super-Resolution*, https://doi.org/10.1109/CVPRW.2017.151
- Agustsson y Timofte (2017), *NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study*, https://data.vision.ee.ethz.ch/cvl/DIV2K/
- Wang et al. (2004), *Image Quality Assessment: From Error Visibility to Structural Similarity*, https://doi.org/10.1109/TIP.2003.819861
- Apuntes y enunciado de APMD, UPM, temas 2–5.

Código inicial elaborado con asistencia de IA. Revisar y declarar el uso de IA según las normas de la asignatura; el estudiante debe comprender y defender el trabajo.
