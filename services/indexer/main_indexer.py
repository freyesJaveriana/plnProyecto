#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main_indexer.py

Orquestador principal del proceso de indexación en Milvus.
Lee archivos JSON generados por pdf_to_json_chunks.py y los indexa en Milvus.

Estructura esperada de los JSON:
[
    {
        "chunk_id": "DOCUMENTO_p1-2_0001",
        "page_number": "1-2",
        "text_content": "Texto del chunk...",
        "source_document": "DOCUMENTO"
    },
    ...
]

Uso en Docker:
    Los archivos JSON deben estar en /data/corpus/
    El script buscará todos los archivos *.json en ese directorio.
"""

import os
import glob
import json
import time
import pandas as pd
from tqdm import tqdm

# Importar función de indexación
from index_milvus import index_data_in_milvus, drop_collection, get_collection_stats

# --- Configuración ---
CORPUS_PATH = os.getenv("CORPUS_PATH", "/data/corpus")  # Ruta en Docker
FILE_PATTERN = "*.json"


def load_json_chunks(json_path: str) -> list:
    """
    Carga los chunks desde un archivo JSON.
    
    Args:
        json_path: Ruta al archivo JSON
        
    Returns:
        Lista de chunks (diccionarios)
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
        return chunks
    except Exception as e:
        print(f"❌ Error cargando {json_path}: {e}")
        return []


def validate_chunk(chunk: dict) -> bool:
    """
    Valida que un chunk tenga todos los campos requeridos.
    
    Args:
        chunk: Diccionario con datos del chunk
        
    Returns:
        True si el chunk es válido
    """
    required_fields = ['chunk_id', 'text_content', 'page_number', 'source_document']
    return all(field in chunk for field in required_fields)


def process_corpus_to_dataframe() -> pd.DataFrame:
    """
    Carga y procesa todos los archivos JSON del corpus.
    
    Returns:
        DataFrame de pandas con todos los chunks consolidados
    """
    print(f"📂 Buscando archivos JSON en: {CORPUS_PATH}")
    
    # Buscar todos los archivos JSON
    json_files = glob.glob(os.path.join(CORPUS_PATH, FILE_PATTERN))
    
    # Filtrar archivos de estadísticas/metadatos
    json_files = [f for f in json_files if not os.path.basename(f).startswith('_')]
    json_files.sort()
    
    if not json_files:
        print(f"❌ No se encontraron archivos '{FILE_PATTERN}' en '{CORPUS_PATH}'")
        print("   Asegúrate de que los archivos JSON estén en la carpeta correcta.")
        return None

    print(f"📄 Se encontraron {len(json_files)} archivos JSON.")
    
    all_chunks = []
    files_processed = 0
    files_failed = 0
    
    for json_path in tqdm(json_files, desc="Cargando archivos JSON"):
        file_name = os.path.basename(json_path)
        
        chunks = load_json_chunks(json_path)
        
        if not chunks:
            files_failed += 1
            continue
        
        # Validar chunks
        valid_chunks = [c for c in chunks if validate_chunk(c)]
        invalid_count = len(chunks) - len(valid_chunks)
        
        if invalid_count > 0:
            print(f"  ⚠️ {file_name}: {invalid_count} chunks inválidos ignorados")
        
        all_chunks.extend(valid_chunks)
        files_processed += 1
    
    print(f"\n📊 Resumen de carga:")
    print(f"   ✅ Archivos procesados: {files_processed}")
    print(f"   ❌ Archivos fallidos: {files_failed}")
    print(f"   📦 Total de chunks cargados: {len(all_chunks)}")
    
    if not all_chunks:
        print("❌ No se pudo cargar ningún chunk del corpus.")
        return None

    # Convertir a DataFrame
    df = pd.DataFrame(all_chunks)
    
    # Asegurar tipos de datos
    df['chunk_id'] = df['chunk_id'].astype(str)
    df['text_content'] = df['text_content'].astype(str)
    df['page_number'] = df['page_number'].astype(str)
    df['source_document'] = df['source_document'].astype(str)
    
    return df


def save_debug_csv(df: pd.DataFrame) -> None:
    """
    Guarda un CSV de depuración con los datos del DataFrame.
    
    Args:
        df: DataFrame con los chunks
    """
    try:
        debug_path = os.path.join(os.path.dirname(CORPUS_PATH), "chunks_debug.csv")
        df.to_csv(debug_path, index=False, encoding='utf-8')
        print(f"📝 CSV de depuración guardado en: {debug_path}")
    except Exception as e:
        print(f"⚠️ Error al guardar CSV de depuración: {e}")


def print_sample_chunks(df: pd.DataFrame, n: int = 3) -> None:
    """
    Imprime una muestra de los chunks cargados.
    
    Args:
        df: DataFrame con los chunks
        n: Número de chunks a mostrar
    """
    print(f"\n📋 Muestra de {n} chunks cargados:")
    print("-" * 60)
    
    for idx, row in df.head(n).iterrows():
        print(f"ID: {row['chunk_id']}")
        print(f"Página(s): {row['page_number']}")
        print(f"Fuente: {row['source_document']}")
        print(f"Texto: {row['text_content'][:150]}...")
        print("-" * 60)


def main():
    """
    Función principal del proceso de indexación.
    """
    print("\n" + "="*60)
    print("🚀 PROCESO DE INDEXACIÓN - CORPUS PDF → MILVUS")
    print("="*60)
    
    start_time = time.time()
    
    # 1. Cargar y procesar el corpus
    print("\n📖 FASE 1: Carga del corpus")
    print("-" * 40)
    
    data_df = process_corpus_to_dataframe()
    
    if data_df is None or data_df.empty:
        print("\n❌ Finalizando: No hay datos para indexar.")
        return 1

    print(f"\n✅ Corpus cargado: {len(data_df)} chunks listos para indexar.")
    
    # Mostrar muestra
    print_sample_chunks(data_df)
    
    # Guardar CSV de depuración
    save_debug_csv(data_df)
    
    # 2. Mostrar estadísticas por documento
    print("\n📊 Distribución de chunks por documento:")
    print("-" * 40)
    chunks_per_doc = data_df['source_document'].value_counts()
    for doc, count in chunks_per_doc.items():
        print(f"   {doc}: {count} chunks")
    
    # 3. Indexar en Milvus
    print("\n" + "="*60)
    print("📥 FASE 2: Indexación en Milvus")
    print("="*60)
    
    try:
        index_data_in_milvus(data_df)
    except Exception as e:
        print(f"\n❌ ERROR FATAL DURANTE INDEXACIÓN: {e}")
        return 1

    # 4. Mostrar estadísticas finales
    print("\n📊 Verificando estadísticas de la colección...")
    stats = get_collection_stats()
    if stats and 'num_entities' in stats:
        print(f"   Entidades en Milvus: {stats['num_entities']}")
    
    # 5. Resumen final
    end_time = time.time()
    elapsed = end_time - start_time
    
    print("\n" + "="*60)
    print("✅ PROCESO DE INDEXACIÓN COMPLETADO")
    print("="*60)
    print(f"⏱️  Tiempo total: {elapsed:.2f} segundos ({elapsed/60:.2f} minutos)")
    print(f"📦 Chunks indexados: {len(data_df)}")
    print(f"📚 Documentos procesados: {len(chunks_per_doc)}")
    print("="*60)
    
    return 0


def reset_collection():
    """
    Elimina la colección existente para reiniciar desde cero.
    Útil durante desarrollo o para reindexar completamente.
    """
    print("\n⚠️ REINICIANDO COLECCIÓN MILVUS")
    print("-" * 40)
    drop_collection()
    print("✅ Colección eliminada. Ejecute main() para reindexar.")


if __name__ == "__main__":
    # Para reiniciar la colección, descomenta la siguiente línea:
    # reset_collection()
    
    exit_code = main()
    exit(exit_code)
