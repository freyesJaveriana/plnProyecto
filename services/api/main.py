import os
import time
from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from contextlib import asynccontextmanager

# --- NUEVAS IMPORTACIONES ---
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
# --- FIN NUEVAS IMPORTACIONES ---

# --- Conectores de Bases de Datos ---
from pymilvus import connections, Collection
from dotenv import load_dotenv

# --- Stack de IA (Embeddings y Generador) ---
import google.generativeai as genai

# --- Variables de Entorno ---
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = os.getenv("MILVUS_PORT", "19530")
MILVUS_ALIAS = "default"

# --- Constantes del Modelo ---
EMBEDDING_MODEL_NAME = 'models/text-embedding-004'  # Modelo de Google
LLM_NAME = 'gemini-flash-latest'
MODEL_DIMENSION = 768

# Constantes de la colección de Milvus
COLLECTION_NAME = "proyecto_corpus"
TEXT_FIELD_NAME = "text_content"
PAGE_FIELD_NAME = "page_number"
SOURCE_FIELD_NAME = "source_document"
VECTOR_FIELD_NAME = "vector_embedding"

# --- Lista de Libros Disponibles ---
AVAILABLE_BOOKS = [
    "BOLETÍN DE CALIDAD HÍDRICA 2007-2009",
    "BOLETÍN DE CALIDAD HÍDRICA 2010",
    "BOLETÍN DE CALIDAD HÍDRICA 2011",
    "BOLETÍN DE CALIDAD HÍDRICA 2012",
    "BOLETÍN DE CALIDAD HÍDRICA 2013",
    "BOLETÍN DE CALIDAD HÍDRICA 2014",
    "BOLETÍN DE CALIDAD HÍDRICA 2015",
    "BOLETÍN DE CALIDAD HÍDRICA 2016-1",
    "BOLETÍN DE CALIDAD HÍDRICA 2016-2",
    "BOLETÍN DE CALIDAD HÍDRICA 2017",
    "BOLETÍN DE CALIDAD HÍDRICA 2019",
    "BOLETÍN DE CALIDAD HÍDRICA 2020",
    "BOLETÍN DE CALIDAD HÍDRICA 2021",
    "BOLETÍN DE CALIDAD HÍDRICA 2022",
    "BOLETÍN DE CALIDAD HÍDRICA 2023",
    "BOLETÍN DE CALIDAD HÍDRICA 2024",
]

# Diccionario global para almacenar los modelos cargados
models = {}


# --- Context Manager "Lifespan" ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Iniciando API...")
    
    load_dotenv()
    
    # Configurar y cargar el LLM de Google
    print(f"Configurando modelo generador (LLM) de Google: {LLM_NAME}")
    try:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY no encontrada. Asegúrate de definirla en el .env")
        
        genai.configure(api_key=api_key)
        
        # Configuración de generación
        generation_config = {
            "temperature": 0.5,
            "top_p": 1,
            "top_k": 1,
            "max_output_tokens": 8192
        }
        safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]
        
        models["llm_model"] = genai.GenerativeModel(
            model_name=LLM_NAME,
            generation_config=generation_config,
            safety_settings=safety_settings
        )
        print("Modelo Generador de Google cargado.")
        
        # Configurar el modelo de Embeddings de Google
        print(f"Configurando modelo de embeddings de Google: {EMBEDDING_MODEL_NAME}")
        models["embedding_model"] = EMBEDDING_MODEL_NAME
        
    except Exception as e:
        print(f"Error fatal al cargar el modelo de Google: {e}")
        models["llm_model"] = None 
        models["embedding_model"] = None
        
    print("Conectando a Milvus...")
    connections.connect(alias=MILVUS_ALIAS, host=MILVUS_HOST, port=MILVUS_PORT)
    
    # Cargar la colección de Milvus en memoria
    try:
        collection = Collection(COLLECTION_NAME)
        collection.load()
        models["milvus_collection"] = collection
        print(f"Colección de Milvus '{COLLECTION_NAME}' cargada.")
    except Exception as e:
        print(f"Error al cargar la colección de Milvus: {e}")
        models["milvus_collection"] = None

    print("--- API Lista y Modelos Cargados ---")
    
    yield
    
    # Código de limpieza al apagar la API
    print("Apagando API...")
    connections.disconnect(MILVUS_ALIAS)
    models.clear()
    print("Recursos liberados.")


# --- Inicialización de FastAPI ---
app = FastAPI(lifespan=lifespan)


# --- Modelos Pydantic (Request/Response) ---
class AskRequest(BaseModel):
    query: str
    k: int = 3  # Número de documentos a recuperar
    books: Optional[List[str]] = None  # Lista de libros a filtrar (None = todos)


class SourceDocument(BaseModel):
    id: str
    content: str
    source_file: str
    page_number: str  # Nuevo campo para número de página


class AskResponse(BaseModel):
    answer: str
    source_documents: List[SourceDocument]
    retrieval_latency_sec: float


class BooksResponse(BaseModel):
    books: List[str]


# --- Lógica RAG: Milvus (Vectorial) con Filtro por Libro ---
def rag_with_milvus(query: str, k: int, books: Optional[List[str]] = None) -> tuple:
    """
    Realiza búsqueda vectorial en Milvus con filtro opcional por libros.
    
    Args:
        query: Consulta del usuario
        k: Número de documentos a recuperar
        books: Lista de nombres de libros a filtrar (sin extensión .json)
               Si es None o lista vacía, busca en todos los libros.
    
    Returns:
        Tupla (lista de documentos, tiempo de recuperación)
    """
    print(f"Recuperando (Milvus) k={k} para: '{query}'")
    if books:
        print(f"  Filtrando por libros: {books}")
    else:
        print("  Sin filtro de libros (buscando en todos)")
    
    try:
        collection = models.get("milvus_collection")    
        model_name = models.get("embedding_model")
        
        if collection is None or model_name is None:
            raise Exception("Colección de Milvus o modelo de embedding no cargado.")            
            
        # 1. Generar embedding del query
        start_embed = time.time()
        result = genai.embed_content(
            model=model_name,
            content=query,
            task_type="retrieval_query"
        )
        query_vector = [result['embedding']]
        print(f"  Embedding de consulta generado en {time.time() - start_embed:.4f}s")
        
        # 2. Construir expresión de filtro para libros
        expr = None
        if books and len(books) > 0:
            # Escapar comillas simples en nombres de libros
            escaped_books = [book.replace("'", "\\'") for book in books]
            # Construir expresión IN para filtrar por source_document
            books_str = "', '".join(escaped_books)
            expr = f"{SOURCE_FIELD_NAME} in ['{books_str}']"
            print(f"  Expresión de filtro: {expr}")
        
        # 3. Ejecutar búsqueda de similitud
        search_params = {
            "metric_type": "L2",
            "params": {"nprobe": 10}
        }
        
        start_search = time.time()
        results = collection.search(
            data=query_vector,
            anns_field=VECTOR_FIELD_NAME,
            param=search_params,
            limit=k,
            expr=expr,  # Filtro por libros
            output_fields=[TEXT_FIELD_NAME, SOURCE_FIELD_NAME, PAGE_FIELD_NAME]
        )
        retrieval_time = time.time() - start_search
        print(f"  Búsqueda completada en {retrieval_time:.4f}s")
        
        # 4. Recolectar contexto y fuentes
        documents = []
        if results and results[0]:
            for hit in results[0]:
                entity = hit.entity
                documents.append(
                    SourceDocument(
                        id=str(hit.id),
                        content=entity.get(TEXT_FIELD_NAME, ''),
                        source_file=entity.get(SOURCE_FIELD_NAME, 'N/A'),
                        page_number=entity.get(PAGE_FIELD_NAME, 'N/A')
                    )
                )
        
        print(f"  Documentos recuperados: {len(documents)}")
        return documents, retrieval_time

    except Exception as e:
        print(f"Error en rag_with_milvus: {e}")
        return [], 0.0


# --- Lógica RAG: Generación (LLM) ---
def generate_answer(query: str, context_docs: List[SourceDocument]) -> str:
    """
    Genera una respuesta usando el LLM de Google basándose en el contexto.
    """
    print(f"Generando respuesta con {LLM_NAME}...")
    
    # Formatear el contexto incluyendo información de página y fuente
    context_parts = []
    for doc in context_docs:
        context_parts.append(
            f"[Fuente: {doc.source_file}, Página(s): {doc.page_number}]\n{doc.content}"
        )
    context = "\n\n".join(context_parts)
    
    prompt = f"""
Usando SOLO el siguiente contexto, responde la pregunta.
Si la respuesta no está en el contexto, di "No tengo información suficiente".
Cuando cites información, menciona el documento fuente y el número de página.

Contexto:
{context}

Pregunta:
{query}

Respuesta (en español):
"""    
    try:
        model = models.get("llm_model")
        if model is None:
            raise Exception("El modelo LLM de Google no está cargado.")
        
        safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]
        
        # Llamada a la API de Gemini
        response = model.generate_content(prompt, safety_settings=safety_settings)
        
        # Verificación de respuesta
        if not response.candidates:
            if response.prompt_feedback:
                error_detail = f"BLOQUEO DE PROMPT. Razón: {response.prompt_feedback.block_reason}."
                print(f"Error en generate_answer: {error_detail}")
                return f"Error al generar la respuesta: {error_detail}"
            else:
                return "Error al generar la respuesta: Respuesta vacía sin feedback."

        candidate = response.candidates[0]
        
        # Aceptamos si se detuvo normalmente (1) o alcanzó límite de tokens (2)
        if candidate.finish_reason.value in [1, 2]:
            return response.text

        # Si no es 1 ni 2, es un error
        error_detail = f"Razón: {candidate.finish_reason.name} ({candidate.finish_reason.value})."
        if candidate.safety_ratings:
            ratings = [f"{r.category.name}: {r.probability.name}" for r in candidate.safety_ratings]
            error_detail += f" Ratings: [{', '.join(ratings)}]"
        
        print(f"Error en generate_answer: {error_detail}")
        return f"Error al generar la respuesta: {error_detail}"
        
    except Exception as e:
        print(f"Error en generate_answer: {e}")
        return f"Error al generar la respuesta: {e}"


# --- Endpoints de la API ---

@app.post("/ask", response_model=AskResponse)
async def post_ask(request: AskRequest):
    """
    Recibe una consulta y realiza búsqueda RAG en Milvus con filtro opcional por libros.
    """
    print(f"Petición recibida: k={request.k}, books={request.books}")
    
    # Validar y normalizar lista de libros
    books_filter = None
    if request.books and len(request.books) > 0:
        # Validar que los libros existan
        invalid_books = [b for b in request.books if b not in AVAILABLE_BOOKS]
        if invalid_books:
            raise HTTPException(
                status_code=400, 
                detail=f"Libros no válidos: {invalid_books}. Use GET /books para ver la lista."
            )
        books_filter = request.books
    
    # Recuperar documentos de Milvus
    source_documents, retrieval_latency = rag_with_milvus(
        request.query, 
        request.k, 
        books_filter
    )
        
    # Generar respuesta
    if not source_documents:
        answer = "No se encontraron documentos relevantes para la consulta."
    else:
        answer = generate_answer(request.query, source_documents)

    return AskResponse(
        answer=answer,
        source_documents=source_documents,
        retrieval_latency_sec=retrieval_latency
    )


@app.get("/books", response_model=BooksResponse)
async def get_books():
    """
    Devuelve la lista de libros disponibles para filtrar.
    """
    return BooksResponse(books=AVAILABLE_BOOKS)


@app.get("/health")
async def health_check():
    """
    Endpoint de salud para verificar que la API esté funcionando.
    """
    return {
        "status": "ok", 
        "models_loaded": list(models.keys()),
        "available_books": len(AVAILABLE_BOOKS)
    }


# --- Endpoints para servir la interfaz web ---

@app.get("/", response_class=FileResponse)
async def read_index():
    """Sirve la página principal de la demo."""
    return "static/index.html"


# Montar directorio estático
app.mount("/static", StaticFiles(directory="static"), name="static")
