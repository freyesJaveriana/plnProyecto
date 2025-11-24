# 🌊 Pipeline RAG: Indexación y Búsqueda Semántica con Milvus y Google AI

Este proyecto implementa un sistema básico de **Generación Aumentada por Recuperación (RAG)**, centrado en el pipeline de indexación de documentos PDF para crear una base de conocimiento vectorial alojada en **Milvus**. La API de consulta utiliza los *embeddings* de Google AI para realizar búsquedas semánticas.

## 🧑‍💻 Integrantes del Grupo
**Grupo 1: Procesamiento de Lenguaje Natural**

* **María del Mar Montenegro Mafla**
* **Juan Sebastián Martínez Bermúdez**
* **Julián Lucena Orjuela**
* **Felipe Reyes Palacio**

---

## 🏗️ Arquitectura del Proyecto (Docker Compose)

El sistema se orquesta mediante `docker-compose.yml`, que define cuatro servicios clave para la funcionalidad completa del RAG:

| Servicio | Imagen/Build | Puerto Público | Descripción | Dependencias |
| :--- | :--- | :--- | :--- | :--- |
| **`milvus`** | `milvusdb/milvus:v2.6.4` | `19530` | **Base de Datos Vectorial Standalone** (con etcd embebido). Almacena los embeddings de los chunks de texto. | N/A |
| **`attu-gui`** | `zilliz/attu:v2.6.1` | `20032` | **Interfaz Gráfica** para Milvus. Permite visualizar colecciones y datos. | `milvus` (saludable) |
| **`api`** | `./services/api` | `20033` | **API REST (FastAPI)** para realizar la consulta RAG. Expone el endpoint de búsqueda semántica. | `milvus` (saludable) |
| **`indexer`** | `./services/indexer` | N/A | **Contenedor de Indexación**. Ejecuta el script para leer JSONs, generar embeddings e insertarlos en Milvus. | `milvus` (saludable) |

### **URLs de Utilización**

| Herramienta | Función | URL de Acceso | Puerto Local |
| :--- | :--- | :--- | :--- |
| **Milvus Attu (GUI)** | Gestión y visualización de la DB vectorial. | `http://190.131.236.58:20032` | `20032` |
| **API de Consulta** | Endpoint para la búsqueda RAG. | `http://ia.infodigg.com:20033` | `20033` |

---

## ⚙️ Flujo del Pipeline de Indexación

Este pipeline transforma documentos PDF en vectores de embedding listos para ser consultados semánticamente en Milvus.

```

┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   PDFs          │ ──► │   JSONs          │ ──► │   Milvus        │
│   (corpus)      │     │   (chunks)       │     │   (vectores)    │
└─────────────────┘     └──────────────────┘     └─────────────────┘
│                       │                        │
│                       │                        │
Script 1:               Archivos               Script 2:
pdf\_to\_json\_chunks.py   intermedios           main\_indexer.py
(ejecutar LOCAL)                              (ejecutar en DOCKER)

```

### **Estructura de Archivos Relevantes**

```

proyecto/
├── docker-compose.yml      \# Definición de la arquitectura
├── .env                    \# Variables de entorno
├── pdf\_to\_json\_chunks.py   \# Script 1: Convierte PDFs a JSON (local)
├── index\_milvus.py         \# Módulo de indexación en Milvus
├── services/
│   ├── api/                \# Contiene la implementación de la API (FastAPI)
│   ├── indexer/            \# Contiene el Script 2 y sus dependencias
│   │   ├── main\_indexer.py \# Script 2: Orquestador Docker
│   ├── milvus/             \# Volúmenes y configs de Milvus
├── data/                   \# Volumen para los JSONs de entrada del indexador
├── requirements\_local.txt  \# Dependencias para script local
├── requirements\_docker.txt \# Dependencias para Docker
└── README.md               \# Este archivo

````

---

## 🛠️ Paso a Paso del Flujo de Trabajo Completo

### Paso 1: Preparar y Chunkear PDFs (Ejecución Local)

Este paso utiliza el script `pdf_to_json_chunks.py` para extraer texto de PDFs y dividirlo en fragmentos (chunks) con solapamiento.

#### A. Requisitos
Instalar las dependencias locales:
```bash
pip install -r requirements_local.txt
# O: pip install pdfplumber nltk tqdm
````

#### B. Preparar Directorios

```bash
# Crear directorio de entrada para tus PDFs
mkdir ./corpus_pdfs

# Copiar tus PDFs al directorio
cp /ruta/a/tus/pdfs/*.pdf ./corpus_pdfs/
```

#### C. Generar JSONs

El script crea chunks de **5 oraciones** con **2 oraciones** de solapamiento por defecto.

```bash
# Ejecutar conversión
python pdf_to_json_chunks.py --input_dir ./corpus_pdfs --output_dir ./json_chunks

# Verificar resultados (debe haber JSONs y un _processing_stats.json)
ls -la ./json_chunks/
```

| Parámetro | Descripción | Default |
|-----------|-------------|---------|
| `--input_dir`, `-i` | Directorio con PDFs | (requerido) |
| `--output_dir`, `-o` | Directorio para JSONs | (requerido) |
| `--chunk_size`, `-s` | Oraciones por chunk | 5 |
| `--overlap`, `-l` | Oraciones de solapamiento | 2 |

#### D. Estructura del JSON de Salida

Cada archivo JSON contiene una lista de objetos como este:

```json
[
    {
        "chunk_id": "BOLETIN_2023_p15-16_0001",
        "page_number": "15-16",
        "text_content": "Primera oración. Segunda oración. Tercera oración. Cuarta oración. Quinta oración.",
        "source_document": "BOLETIN_2023"
    },
    ...
]
```

| Campo | Descripción |
|-------|-------------|
| `chunk_id` | ID único: `{archivo}_p{páginas}_{consecutivo}` (Clave Primaria en Milvus) |
| `page_number` | Página(s) de origen |
| `text_content` | Texto del chunk |
| `source_document` | Nombre del PDF sin extensión |

-----

### Paso 2: Indexar en Milvus (Ejecución en Docker)

Este paso se ejecuta dentro del contenedor `indexer`, que tiene acceso a los volúmenes de datos y a la instancia de Milvus.

#### A. Configuración de Variables de Entorno

1.  **Crear archivo `.env`** en la raíz del proyecto para la API key de Google.
    ```env
    GOOGLE_API_KEY=tu_api_key_aqui
    # Las siguientes son opcionales ya que usan los defaults de docker-compose
    MILVUS_HOST=milvus
    MILVUS_PORT=19530
    ```
    > **Nota:** El servicio `indexer` lee las variables `MILVUS_HOST` y `MILVUS_PORT` de su propio *entorno* definido en `docker-compose.yml`, que apunta al servicio `milvus`.

| Variable | Descripción | Default (en indexer) |
|----------|-------------|----------------------|
| `CORPUS_PATH` | Ruta a los JSONs dentro del contenedor | `/data/corpus` |
| `GOOGLE_API_KEY` | API key de Google AI | (requerido) |
| `MILVUS_HOST` | Host de Milvus | `milvus` |
| `MILVUS_PORT` | Puerto de Milvus | `19530` |

#### B. Copiar JSONs al Volumen de Docker

Los archivos JSON generados deben copiarse al volumen que el contenedor `indexer` mapea a `/data/corpus`.

```bash
# Copiar el contenido de la carpeta local './json_chunks/'
# al volumen montado en el contenedor 'indexer-script' en '/data/corpus/'
docker cp ./json_chunks/. indexer-script:/data/corpus/
```

#### C. Ejecutar la Indexación

Una vez que los archivos están en el volumen, se ejecuta el script principal en el contenedor.

```bash
# Entrar al contenedor
docker exec -it indexer-script bash

# Ejecutar indexación (utiliza google-generativeai para embeddings)
python main_indexer.py
```

-----

## 📊 Esquema de la Colección de Milvus

La colección creada por el indexador se llama `taller_rag_corpus` y tiene el siguiente esquema, crucial para el almacenamiento y la recuperación:

| Campo | Tipo | Tamaño Máximo | Descripción |
|-------|------|---------------|-------------|
| `doc_id` | VARCHAR | 256 | ID único del chunk (Clave Primaria) |
| `text_content` | VARCHAR | 65535 | Texto completo del chunk (para recuperación) |
| `page_number` | VARCHAR | 32 | Número(s) de página |
| `source_document` | VARCHAR | 512 | Nombre del documento fuente |
| `vector_embedding` | FLOAT\_VECTOR | 768 | Embedding del texto (Generado con Google AI) |

-----

## 🔎 Ejemplo de Consulta Directa a Milvus

Este es un ejemplo de cómo la API realiza una búsqueda por similitud vectorial, utilizando un embedding de consulta para encontrar los chunks de texto más relevantes.

```python
from pymilvus import connections, Collection
import google.generativeai as genai

# Conectar al servicio Milvus
connections.connect(host="milvus", port="19530") # O "localhost" si lo ejecuta fuera de docker-compose
collection = Collection("taller_rag_corpus")
collection.load()

# 1. Generar embedding de la consulta
query = "¿Cuál es la calidad del agua en el río Bogotá?"
result = genai.embed_content(
    model="models/text-embedding-004",
    content=query,
    task_type="retrieval_query"
)
query_vector = result['embedding']

# 2. Buscar por similitud vectorial (L2)
search_params = {"metric_type": "L2", "params": {"ef": 64}}
results = collection.search(
    data=[query_vector],
    anns_field="vector_embedding",
    param=search_params,
    limit=5,
    output_fields=["text_content", "page_number", "source_document"]
)

# 3. Mostrar resultados (los hits para el RAG)
for hits in results:
    for hit in hits:
        print(f"Score: {hit.score}")
        print(f"Documento: {hit.entity.get('source_document')}")
        print(f"Página(s): {hit.entity.get('page_number')}")
        print(f"Texto: {hit.entity.get('text_content')[:200]}...")
        print("-" * 50)
```

-----

## 💡 Funciones Auxiliares y Solución de Problemas

### Funciones de Mantenimiento

Estas funciones se definen en los módulos de indexación y pueden ser útiles para el mantenimiento:

| Función | Descripción | Uso (ejemplo) |
| :--- | :--- | :--- |
| `reset_collection()` | Elimina y recrea la colección `taller_rag_corpus`. | `from main_indexer import reset_collection; reset_collection()` |
| `get_collection_stats()` | Retorna el número de entidades y la salud de la colección. | `from index_milvus import get_collection_stats; print(get_collection_stats())` |

### Solución de Problemas Comunes

  * **Error: "Timeout esperando a Milvus"**

      * Verifica el estado de los contenedores: `docker-compose ps`
      * Revisa los logs del servicio Milvus: `docker-compose logs milvus`

  * **Error: "GOOGLE\_API\_KEY no encontrada" (en `indexer` o `api`)**

      * Asegúrate de que la variable `GOOGLE_API_KEY` esté definida en el archivo `.env` y que el archivo esté en la raíz del proyecto. El `docker-compose.yml` lo inyecta a los contenedores.

  * **Error: "No se encontraron archivos JSON" (en `indexer`)**

      * Verifica que copiaste los archivos correctamente al volumen: `docker cp ./json_chunks/. indexer-script:/data/corpus/`
      * Dentro del contenedor `indexer-script`, verifica la ruta: `docker exec -it indexer-script ls /data/corpus/`

  * **Chunks vacíos o muy pocos**

      * Verifica que los PDFs tienen texto extraíble (no son imágenes escaneadas). Prueba con la librería `pdfplumber` directamente en el PDF problemático.

<!-- end list -->

