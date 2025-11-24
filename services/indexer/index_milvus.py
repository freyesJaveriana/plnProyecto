#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
index_milvus.py

Script para indexar chunks de texto en Milvus desde archivos JSON.
Los archivos JSON deben contener chunks con la estructura:
  - chunk_id: identificador único
  - page_number: número(s) de página de origen
  - text_content: texto del chunk
  - source_document: nombre del documento fuente

Usa Google Generative AI para generar embeddings.
"""

import os
import time
from pymilvus import (
    connections, utility, FieldSchema, CollectionSchema,
    DataType, Collection
)
from tqdm import tqdm
from dotenv import load_dotenv
import google.generativeai as genai

# --- Constantes y Variables de Entorno ---
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
MILVUS_ALIAS = "default"

# --- Configuración del Modelo y Colección ---
MODEL_NAME = 'models/text-embedding-004'  # Modelo de Google
MODEL_DIMENSION = 768

COLLECTION_NAME = "proyecto_corpus"

# Nombres de campos en Milvus
ID_FIELD_NAME = "doc_id"
TEXT_FIELD_NAME = "text_content"
PAGE_FIELD_NAME = "page_number"
SOURCE_FIELD_NAME = "source_document"
VECTOR_FIELD_NAME = "vector_embedding"

METRIC_TYPE = "L2"  # Métrica de distancia (L2 = Euclidiana)


def wait_for_milvus(timeout: int = 120) -> bool:
    """
    Espera a que Milvus esté disponible antes de continuar.
    
    Args:
        timeout: Tiempo máximo de espera en segundos
        
    Returns:
        True si la conexión fue exitosa, False si hubo timeout
    """
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        try:
            connections.connect(
                alias=MILVUS_ALIAS,
                host=MILVUS_HOST,
                port=MILVUS_PORT
            )
            connections.disconnect(MILVUS_ALIAS)
            print("✅ Conexión con Milvus exitosa.")
            return True
        except Exception:
            print("⏳ Esperando a Milvus...")
            time.sleep(5)
    
    print(f"❌ Error: Timeout esperando a Milvus en {MILVUS_HOST}:{MILVUS_PORT}")
    return False


def create_milvus_collection() -> Collection:
    """
    Define y crea la colección en Milvus si no existe.
    Incluye campos para: ID, texto, número de página, documento fuente y vector.
    
    Returns:
        Objeto Collection de Milvus
    """
    if utility.has_collection(COLLECTION_NAME, using=MILVUS_ALIAS):
        print(f"📦 Colección '{COLLECTION_NAME}' ya existe.")
        return Collection(COLLECTION_NAME, using=MILVUS_ALIAS)

    print(f"📦 Creando colección '{COLLECTION_NAME}'...")
    
    # 1. Definir campos
    field_id = FieldSchema(
        name=ID_FIELD_NAME,
        dtype=DataType.VARCHAR,
        is_primary=True,
        auto_id=False,
        max_length=256
    )
    
    field_text = FieldSchema(
        name=TEXT_FIELD_NAME,
        dtype=DataType.VARCHAR,
        max_length=65535
    )
    
    field_page = FieldSchema(
        name=PAGE_FIELD_NAME,
        dtype=DataType.VARCHAR,
        max_length=32  # Suficiente para "123-456"
    )
    
    field_source = FieldSchema(
        name=SOURCE_FIELD_NAME,
        dtype=DataType.VARCHAR,
        max_length=512
    )
    
    field_vector = FieldSchema(
        name=VECTOR_FIELD_NAME,
        dtype=DataType.FLOAT_VECTOR,
        dim=MODEL_DIMENSION
    )

    # 2. Crear esquema
    schema = CollectionSchema(
        fields=[field_id, field_text, field_page, field_source, field_vector],
        description="Colección RAG con chunks de documentos PDF"
    )

    # 3. Crear colección
    collection = Collection(
        name=COLLECTION_NAME,
        schema=schema,
        using=MILVUS_ALIAS
    )
    
    print(f"✅ Colección '{COLLECTION_NAME}' creada.")
    
    # 4. Crear índice HNSW
    print(f"🔨 Creando índice HNSW para '{VECTOR_FIELD_NAME}'...")
    index_params = {
        "metric_type": METRIC_TYPE,
        "index_type": "HNSW",
        "params": {"M": 8, "efConstruction": 64}
    }
    collection.create_index(
        field_name=VECTOR_FIELD_NAME,
        index_params=index_params
    )
    print("✅ Índice creado.")
    
    return collection


def embed_content_batch(texts: list) -> list:
    """
    Genera embeddings para un lote de textos usando la API de Google.
    
    Args:
        texts: Lista de textos a embedear
        
    Returns:
        Lista de vectores de embedding
    """
    try:
        result = genai.embed_content(
            model=MODEL_NAME,
            content=texts,
            task_type="retrieval_document"
        )
        return result['embedding']
    except Exception as e:
        print(f"❌ Error al generar embedding: {e}")
        # Devuelve vectores nulos si falla
        return [[0.0] * MODEL_DIMENSION] * len(texts)


def index_data_in_milvus(data_df) -> None:
    """
    Función principal para indexar datos en Milvus.
    Recibe un DataFrame de pandas con los datos del corpus.
    
    El DataFrame debe tener las columnas:
      - chunk_id
      - text_content
      - page_number
      - source_document
    
    Args:
        data_df: DataFrame de pandas con los chunks
    """
    print("\n" + "="*60)
    print("📥 INICIANDO INDEXACIÓN EN MILVUS")
    print("="*60)
    
    # 1. Esperar y conectar a Milvus
    if not wait_for_milvus():
        print("❌ Asegúrese de que el contenedor 'milvus' esté corriendo.")
        print("   Ejecute: docker-compose ps")
        return
    
    # 2. Cargar API key de Google
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    
    if not api_key:
        raise ValueError(
            "❌ GOOGLE_API_KEY no encontrada. "
            "Asegúrate de definirla en el archivo .env"
        )
    
    genai.configure(api_key=api_key)
    print(f"🤖 Usando modelo de embeddings: '{MODEL_NAME}'")
    
    # 3. Conectar a Milvus
    connections.connect(
        alias=MILVUS_ALIAS,
        host=MILVUS_HOST,
        port=MILVUS_PORT
    )

    # 4. Obtener/Crear Colección
    collection = create_milvus_collection()

    # 5. Verificar datos
    if data_df is None or data_df.empty:
        print("⚠️ No se proporcionaron datos (DataFrame vacío) para indexar.")
        collection.load()
        connections.disconnect(MILVUS_ALIAS)
        return

    # Verificar columnas requeridas
    required_columns = ['chunk_id', 'text_content', 'page_number', 'source_document']
    missing_columns = [col for col in required_columns if col not in data_df.columns]
    
    if missing_columns:
        raise ValueError(
            f"❌ Faltan columnas requeridas en el DataFrame: {missing_columns}"
        )

    print(f"📊 Total de chunks a indexar: {len(data_df)}")
    
    # 6. Indexar en lotes
    batch_size = 100
    
    try:
        for i in tqdm(range(0, len(data_df), batch_size), desc="Indexando"):
            batch = data_df.iloc[i:i + batch_size]
            
            # Preparar datos del lote
            ids_batch = batch['chunk_id'].astype(str).tolist()
            text_batch = batch['text_content'].astype(str).tolist()
            page_batch = batch['page_number'].astype(str).tolist()
            source_batch = batch['source_document'].astype(str).tolist()
            
            # Generar embeddings
            embeddings_batch = embed_content_batch(text_batch)
            
            # Preparar entidades para Milvus (orden según esquema)
            entities = [
                ids_batch,        # doc_id
                text_batch,       # text_content
                page_batch,       # page_number
                source_batch,     # source_document
                embeddings_batch  # vector_embedding
            ]
            
            # Insertar en Milvus
            collection.insert(entities)
            
            # Pequeña pausa para respetar límites de API
            time.sleep(0.1)
        
        # 7. Flush y cargar
        print("\n💾 Guardando datos en Milvus...")
        collection.flush()
        
        print(f"✅ Indexación completada. Total: {len(data_df)} vectores.")
        
        print("📤 Cargando colección en memoria...")
        collection.load()
        print("✅ Colección cargada y lista para búsqueda.")

    except Exception as e:
        print(f"\n❌ Error durante la indexación: {e}")
        print("Verifica los nombres de las columnas y la conexión.")
        raise
    
    finally:
        connections.disconnect(MILVUS_ALIAS)
    
    print("\n" + "="*60)
    print("✅ INDEXACIÓN EN MILVUS FINALIZADA")
    print("="*60)


def drop_collection() -> None:
    """
    Elimina la colección existente en Milvus.
    Útil para reiniciar la indexación desde cero.
    """
    if not wait_for_milvus():
        return
    
    connections.connect(
        alias=MILVUS_ALIAS,
        host=MILVUS_HOST,
        port=MILVUS_PORT
    )
    
    if utility.has_collection(COLLECTION_NAME, using=MILVUS_ALIAS):
        print(f"🗑️ Eliminando colección '{COLLECTION_NAME}'...")
        utility.drop_collection(COLLECTION_NAME, using=MILVUS_ALIAS)
        print("✅ Colección eliminada.")
    else:
        print(f"ℹ️ La colección '{COLLECTION_NAME}' no existe.")
    
    connections.disconnect(MILVUS_ALIAS)


def get_collection_stats() -> dict:
    """
    Obtiene estadísticas de la colección en Milvus.
    
    Returns:
        Diccionario con estadísticas de la colección
    """
    if not wait_for_milvus():
        return {}
    
    connections.connect(
        alias=MILVUS_ALIAS,
        host=MILVUS_HOST,
        port=MILVUS_PORT
    )
    
    stats = {}
    
    if utility.has_collection(COLLECTION_NAME, using=MILVUS_ALIAS):
        collection = Collection(COLLECTION_NAME, using=MILVUS_ALIAS)
        collection.load()
        
        stats = {
            "collection_name": COLLECTION_NAME,
            "num_entities": collection.num_entities,
            "schema": str(collection.schema)
        }
    else:
        stats = {"error": f"Colección '{COLLECTION_NAME}' no existe"}
    
    connections.disconnect(MILVUS_ALIAS)
    
    return stats
