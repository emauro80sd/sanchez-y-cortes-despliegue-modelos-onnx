# Despliegue automático de modelos ONNX · MLOps (Proyecto final)

[![CI/CD dev](https://github.com/emauro80sd/sanchez-y-cortes-despliegue-modelos-onnx/actions/workflows/cicd.yaml/badge.svg?branch=dev)](https://github.com/emauro80sd/sanchez-y-cortes-despliegue-modelos-onnx/actions/workflows/cicd.yaml?query=branch%3Adev)
[![CI/CD prod](https://github.com/emauro80sd/sanchez-y-cortes-despliegue-modelos-onnx/actions/workflows/cicd.yaml/badge.svg?branch=prod)](https://github.com/emauro80sd/sanchez-y-cortes-despliegue-modelos-onnx/actions/workflows/cicd.yaml?query=branch%3Aprod)

* **Integrantes:** Edgar Mauricio Sanchez Duran y Juan Camilo Cortes Jaramillo
* **Curso:** MLOps · Maestría en Inteligencia Artificial Aplicada · Universidad Icesi

| Entorno | Rama | Endpoint (Azure Container Apps) | Predicciones registradas (Blob Storage) |
|---|---|---|---|
| **dev** | `dev` | <https://mnist-dev.proudsand-d416ba3e.eastus2.azurecontainerapps.io> | `mlops/predicciones/predicciones_dev.txt` |
| **prod** | `prod` | <https://mnist-prod.proudsand-d416ba3e.eastus2.azurecontainerapps.io> | `mlops/predicciones/predicciones_prod.txt` |

---

## 1. El problema y la solución

Ya existe un modelo en producción y periódicamente aparecen **modelos nuevos** (re-entrenados, cuantizados, con otra versión de ONNX…). Desplegarlos a mano es lento y riesgoso. Este repositorio implementa un **sistema de despliegue automático**: basta con cambiar **una línea** (la versión del modelo en [`config/modelo.env`](config/modelo.env)) y hacer *push*. El pipeline de GitHub Actions:

1. **Descarga** el modelo y los datos de prueba de Azure Blob Storage (no están en el repositorio).
2. **Prueba** el modelo: que responda con entradas definidas y que sus métricas no empeoren frente al modelo que está en producción.
3. **Construye** la imagen de Docker con el modelo y la publica en Azure Container Registry.
4. **Despliega** la imagen en Azure Container Apps como revisión candidata, le hace una **prueba de humo** y solo entonces le pasa el **100 % del tráfico**.

Si cualquier paso falla, el endpoint sigue atendiendo con el modelo anterior.

La aplicación de ejemplo reconoce **dígitos escritos a mano**: el usuario dibuja un número en la página web y el modelo ONNX lo clasifica. Cada predicción queda escrita como una línea en un archivo **TXT** del almacenamiento (uno por entorno) para monitoreo futuro.

## 2. Arquitectura

```mermaid
flowchart LR
    subgraph GH["GitHub"]
        DEV["rama dev"]
        PROD["rama prod"]
        GA["GitHub Actions<br/>test → build → deploy → promote"]
    end
    subgraph AZ["Azure (rg-mlops-onnx)"]
        BLOB[("Blob Storage<br/>stmlopsonnxsc/mlops")]
        ACR[("Container Registry<br/>mnist-app")]
        ADEV["Container App<br/>mnist-dev"]
        APROD["Container App<br/>mnist-prod"]
    end
    U(["Usuario final"])

    DEV -- push --> GA
    PROD -- "push / merge de PR" --> GA
    GA -- "OIDC (sin secretos)" --> AZ
    BLOB -- "modelo .onnx + datos de prueba" --> GA
    GA -- "docker push" --> ACR
    ACR --> ADEV & APROD
    U -- "dibuja un dígito" --> ADEV & APROD
    ADEV -- "predicciones_dev.txt" --> BLOB
    APROD -- "predicciones_prod.txt" --> BLOB
```

| Componente | Servicio | Para qué |
|---|---|---|
| Código y pipeline | GitHub + GitHub Actions | Ramas `dev` y `prod`, workflow de CI/CD |
| Registro de modelos, datos y predicciones (el «bucket») | Azure Blob Storage, contenedor privado `mlops` | `.onnx` versionados, set de prueba, TXT de predicciones, historial de despliegues |
| Registro de imágenes | Azure Container Registry | Imágenes de Docker etiquetadas por entorno, versión y commit |
| Endpoints | Azure Container Apps (`mnist-dev`, `mnist-prod`) | Contenedor con FastAPI; HTTPS, revisiones con división de tráfico, escala a cero |
| Autenticación GitHub → Azure | Identidad administrada + credenciales federadas OIDC | Sin secretos en el repositorio; solo este repositorio puede desplegar |

El proyecto corre con la suscripción **Azure for Students**: Container Apps escala a cero y está dentro de su cuota gratuita mensual, el almacenamiento ocupa unos pocos MB y el único costo fijo es el Container Registry Basic (≈ USD 5 al mes).

### Contenido del almacenamiento

```text
https://stmlopsonnxsc.blob.core.windows.net/mlops/
├── modelos/mnist/                  ← registro de modelos (una carpeta inmutable por versión)
│   ├── 1.0.0/model.onnx + metadata.json
│   └── 2.0.0/model.onnx + metadata.json
├── datos/prueba/mnist_test.npz     ← 10.000 imágenes de prueba con su etiqueta
├── predicciones/
│   ├── predicciones_dev.txt        ← una línea por cada llamada al endpoint dev
│   └── predicciones_prod.txt       ← una línea por cada llamada al endpoint prod
└── despliegues/
    ├── dev.json / prod.json        ← qué modelo atiende cada endpoint y con qué métricas
    └── historial.txt               ← una línea por despliegue
```

## 3. El modelo ONNX

Se usa la familia **MNIST** del [ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist) (página oficial de modelos de ONNX): una red convolucional que recibe una imagen de 28×28 píxeles en escala de grises y devuelve un puntaje por cada dígito del 0 al 9.

| Versión en el registro | Archivo original del Zoo | Descripción | Tamaño | Accuracy (10.000 imágenes) |
|---|---|---|---|---|
| `1.0.0` | `mnist-8.onnx` | CNN en precisión FP32, opset 8 | 26 KB | 0.9891 |
| `2.0.0` | `mnist-12-int8.onnx` | La misma CNN **cuantizada a INT8**, opset 12 | 11 KB (−59 %) | 0.9892 |

* **Entrada:** tensor `float32` de forma `(1, 1, 28, 28)`, fondo negro y trazo blanco, píxeles en escala **0-255** (el modelo cuantizado está calibrado en esa escala; con 0-1 su accuracy cae a 0.55).
* **Salida:** tensor `(1, 10)`; la aplicación aplica *softmax* para obtener probabilidades.
* **Dónde vive:** en Blob Storage, `mlops/modelos/mnist/<versión>/model.onnx`. El repositorio **solo guarda la referencia** ([`config/modelo.env`](config/modelo.env)); `.gitignore` excluye `*.onnx` y el pipeline falla si alguien versiona un modelo.
* **Integridad:** cada versión tiene un `metadata.json` con su SHA-256. El pipeline verifica el hash al descargar y la etapa build comprueba que construye **exactamente el mismo archivo** que pasó las pruebas.

## 4. Ramas y flujo de trabajo

| Rama | Entorno | Qué pasa con un push |
|---|---|---|
| `dev` | desarrollo | Pipeline completo → actualiza el endpoint **mnist-dev** |
| `prod` | producción (rama por defecto, protegida) | Pipeline completo → actualiza el endpoint **mnist-prod** |

* A `prod` solo se llega con un **pull request desde `dev`**; el PR ejecuta la etapa `test` y debe pasar antes del merge.
* El merge es un *push* a `prod`, que dispara el pipeline completo hacia producción.

### Cómo desplegar un modelo nuevo

```bash
# 1. Publicar la nueva versión en el registro de modelos (Blob Storage)
python -m scripts.publicar_modelo --onnx mnist-12-int8.onnx --version 2.0.0 \
    --origen "ONNX Model Zoo · mnist-12-int8" --descripcion "CNN cuantizada a INT8"

# 2. Apuntar la rama dev a esa versión y hacer push → se despliega en dev
#    config/modelo.env:  MODEL_VERSION=2.0.0
git commit -am "Desplegar modelo 2.0.0 en dev" && git push origin dev

# 3. Si dev está bien, PR dev → prod; al hacer merge se despliega en prod
gh pr create --base prod --head dev --title "Promover modelo 2.0.0 a producción"
```

## 5. Pipeline de CI/CD ([`.github/workflows/cicd.yaml`](.github/workflows/cicd.yaml))

Se ejecuta en cada **push a `dev` o `prod`** (y la etapa `test` también en cada PR hacia `prod`).

```mermaid
flowchart LR
    T["<b>test</b><br/>descarga modelo y datos<br/>pytest: 52 pruebas"] --> B["<b>build</b><br/>descarga el mismo modelo<br/>docker build + prueba local<br/>push a Container Registry"]
    B --> D["<b>deploy</b><br/>nueva revisión en Container Apps<br/>etiqueta «candidata», 0 % tráfico"]
    D --> P["<b>promote</b><br/>prueba de humo a la candidata<br/>100 % del tráfico<br/>registro del despliegue"]
```

| Etapa | Qué hace |
|---|---|
| **test** | Verifica que no haya `.onnx`/`.npz` en el repositorio; lee `config/modelo.env`; entra a Azure por OIDC; descarga de Blob Storage el modelo, los 10.000 datos de prueba y la línea base de producción; corre `pytest`; publica la tabla de métricas en el resumen del *run* y guarda los reportes. |
| **build** | Descarga el modelo (verificando que su SHA-256 sea el que pasó las pruebas), construye la imagen de Docker, la arranca y le hace una prueba rápida, y la publica en Container Registry con las etiquetas `<entorno>-<versión>-<commit>` y `<entorno>-latest`. |
| **deploy** | Crea una **revisión nueva** de la Container App del entorno (`mnist-dev` o `mnist-prod`) con la etiqueta `candidata` y **0 % del tráfico**: tiene su propia URL de prueba mientras los usuarios siguen en la revisión anterior. |
| **promote** | Prueba de humo contra la candidata (salud, versión, predicción de un 7 real y registro en el TXT). Si pasa, le asigna el **100 % del tráfico** y escribe `despliegues/<entorno>.json` e `historial.txt` en Blob Storage. El *run* queda asociado al *environment* `dev` o `prod` de GitHub con el enlace al endpoint. |

## 6. Datos de prueba

* **Fuente:** el set de prueba oficial de MNIST (10.000 imágenes, archivos `t10k` en formato IDX), tomado de un espejo público.
* **Almacenamiento:** se convirtió una sola vez a `mnist_test.npz` (imágenes `uint8` 28×28 + etiquetas) y se subió a Blob Storage con [`scripts/preparar_datos_prueba.py`](scripts/preparar_datos_prueba.py).
* **Uso:** la etapa `test` los descarga en cada ejecución con [`scripts/descargar_artefactos.py`](scripts/descargar_artefactos.py). No existen en el repositorio.

## 7. Pruebas unitarias ([`tests/`](tests))

| Archivo | Qué prueba |
|---|---|
| [`test_modelo.py`](tests/test_modelo.py) | **Prueba 1 — el modelo responde con datos de entrada definidos:** contrato de entrada/salida; una imagen fija de cada dígito (índices definidos del set de prueba) se clasifica bien; con entradas sintéticas (en blanco, saturada, ruido) responde 10 probabilidades válidas; es determinista; rechaza entradas inválidas; la versión y el SHA-256 coinciden con la referencia. |
| [`test_metricas.py`](tests/test_metricas.py) | **Prueba 2 — sin cambio significativo en la métrica:** accuracy ≥ 0.97; accuracy no cae más de 0.01 frente al modelo en producción (`despliegues/prod.json`); recall de cada dígito ≥ 0.95. Umbrales en `config/modelo.env`. |
| [`test_preprocesamiento.py`](tests/test_preprocesamiento.py) | Un dibujo del navegador (imagen ampliada a 280×280) y una foto con fondo blanco se convierten al formato MNIST y se reconocen. |
| [`test_api.py`](tests/test_api.py) | La API y la página responden; cada predicción **agrega una línea** al TXT; `/predicciones` devuelve las últimas; las solicitudes inválidas responden 422 y no se registran. |

Un modelo con los pesos alterados (accuracy 0.938) falla las tres pruebas de métricas, así que el pipeline se detiene en `test` y nunca llega a desplegarse.

## 8. La aplicación (FastAPI + página web)

| Ruta | Descripción |
|---|---|
| `GET /` | Página para **dibujar un dígito**, ver la predicción con sus probabilidades y las últimas líneas del TXT. Muestra el entorno (DEV/PROD) y la versión del modelo. |
| `POST /predecir` | Predice. Recibe `imagen_base64` (PNG/JPG) o `pixeles` (28×28, 0-255). Agrega una línea al TXT del entorno. |
| `GET /predicciones?n=20` | Últimas líneas del TXT de predicciones del entorno. |
| `GET /info` · `GET /salud` | Versión del modelo, metadata, commit y destino del registro · verificación de salud. |
| `GET /docs` | Documentación interactiva (Swagger). |

```bash
curl -X POST "$URL/predecir" -H "Content-Type: application/json" \
     -d '{"imagen_base64": "<PNG en base64>", "origen": "api"}'
```

## 9. Registro de predicciones (TXT)

Cada llamada a `/predecir` agrega **una línea** al archivo de su entorno en Blob Storage:

```text
2026-12-03T15:42:10Z | entorno=prod | modelo=mnist:2.0.0 | prediccion=7 | confianza=0.9998 | latencia_ms=1.84 | origen=web | id=4f6c1a2b9e01
```

Los archivos son **Append Blobs**, un tipo de blob de Azure pensado para bitácoras: cada escritura agrega un bloque al final de forma atómica, así que dos peticiones simultáneas nunca se pisan y no hay que reescribir el archivo ([`app/registro.py`](app/registro.py)). Los contenedores escriben con su **identidad administrada**; no hay llaves de acceso.

## 10. Infraestructura en Azure

[`infra/setup_azure.sh`](infra/setup_azure.sh) crea todo una sola vez en el grupo `rg-mlops-onnx`: cuenta de almacenamiento privada y sin llaves de acceso, Container Registry, entorno de Container Apps, dos identidades administradas con **mínimo privilegio** (`id-mnist-runtime` para los contenedores y `id-github-deployer` para el pipeline) y las **credenciales federadas OIDC** de GitHub (ramas `dev`/`prod`, pull requests y environments). Al final imprime las variables del repositorio que usa el workflow. No hay secretos en el repositorio.

| Identidad | Permisos |
|---|---|
| `id-mnist-runtime` | `AcrPull` en el registro · `Storage Blob Data Contributor` en el almacenamiento |
| `id-github-deployer` | `Contributor` en el grupo de recursos · `AcrPush` en el registro · `Storage Blob Data Contributor` en el almacenamiento |

## 11. Estructura del repositorio

```text
.
├── .github/workflows/cicd.yaml     # Pipeline: test → build → deploy → promote
├── config/modelo.env               # ★ Referencia al modelo (versión + almacenamiento) y umbrales
├── app/                            # Servicio que va dentro del contenedor
│   ├── main.py                     #   FastAPI: página, /predecir, /predicciones, /info, /salud
│   ├── modelo.py                   #   Carga del modelo con ONNX Runtime y predicción
│   ├── preprocesamiento.py         #   Dibujo o foto → formato MNIST (28x28 centrado)
│   ├── registro.py                 #   Una línea por predicción en el TXT (Append Blob)
│   ├── nube.py                     #   Cliente de Blob Storage con identidad de Entra ID
│   └── static/                     #   index.html, app.js, estilos.css
├── scripts/                        # Herramientas del pipeline (no van al contenedor)
│   ├── descargar_artefactos.py     #   Blob Storage → artefactos/ (modelo, datos, línea base)
│   ├── publicar_modelo.py          #   Registra una versión nueva del modelo
│   ├── preparar_datos_prueba.py    #   Sube el set de prueba (una vez)
│   ├── prueba_humo.py              #   Verifica un endpoint desplegado
│   ├── registrar_despliegue.py     #   despliegues/<entorno>.json + historial.txt
│   └── resumen_metricas.py         #   Tabla de métricas para el resumen del run
├── tests/                          # Pruebas unitarias (pytest)
├── infra/setup_azure.sh            # Infraestructura de Azure (una vez)
├── Dockerfile · .dockerignore      # Imagen del servicio (el modelo se copia desde artefactos/)
├── requirements.txt                # Dependencias del servicio
└── requirements-dev.txt            # + pytest, httpx y onnx para el pipeline
```

## 12. Ejecución local

Necesita Azure CLI con una sesión iniciada (`az login`) y permiso de lectura sobre el almacenamiento.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
python -m scripts.descargar_artefactos              # modelo + datos de prueba desde Blob Storage
pytest                                              # pruebas
uvicorn app.main:app --reload --port 8080           # http://localhost:8080
```

Con Docker:

```bash
python -m scripts.descargar_artefactos --solo-modelo
docker build -t mnist-app .
docker run -p 8080:8080 -e ENTORNO=local mnist-app
```

## 13. Limitaciones y trabajo futuro

* Un Append Blob admite hasta 50.000 escrituras. Para más tráfico convendría rotar el TXT por día o enviar los eventos a Event Hubs o Log Analytics.
* Las predicciones no guardan la imagen de entrada. Para detectar *drift* habría que almacenar una muestra de entradas.
* El modelo de ejemplo es pequeño; un modelo grande se cargaría desde Blob Storage al arrancar el contenedor en lugar de copiarse en la imagen.
