import os
import google.generativeai as genai
# IMPORTAÇÃO NOVA NECESSÁRIA:
from google.generativeai.types import HarmCategory, HarmBlockThreshold
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import chromadb
from dotenv import load_dotenv

load_dotenv()

# --- MODELOS ---
class Message(BaseModel):
    role: str
    content: str

class GenerateRequest(BaseModel):
    pergunta: str
    historico: List[Message] = []
    top_k: int = 5

class GenerateResponse(BaseModel):
    resposta_final: str
    contexto_usado: List[Dict[str, Any]]
    tokens_gastos: int = 0

app = FastAPI(
    title="API Assistente de Cuidadores",
    version="2.3.0"
)

# --- CONFIG ---
API_KEY = os.getenv("GEMINI_API_KEY")
genai.configure(api_key=API_KEY)

chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="guia_cuidador")

# Modelos
MODELO_EMBEDDING = "models/text-embedding-004"
MODELO_GENERATIVO = "gemini-flash-latest"

@app.post("/generate_answer", response_model=GenerateResponse)
async def generate_answer(request: GenerateRequest):
    print(f"--- Pergunta: {request.pergunta} ---")

    # 1. Embedding & RAG
    try:
        embedding_pergunta = genai.embed_content(
            model=MODELO_EMBEDDING,
            content=request.pergunta,
            task_type="RETRIEVAL_QUERY"
        )["embedding"]

        results = collection.query(
            query_embeddings=[embedding_pergunta],
            n_results=request.top_k
        )
        
        contexto_itens = []
        contexto_texto = ""
        
        if results['documents']:
            for i, doc in enumerate(results['documents'][0]):
                meta = results['metadatas'][0][i] if results['metadatas'] else {}
                # Correção da chave fonte/source
                nome_fonte = meta.get('fonte', meta.get('source', 'Desconhecido'))
                
                contexto_itens.append({
                    "fonte": nome_fonte,
                    "conteudo": doc,
                    "metadados": meta
                })
                contexto_texto += f"\n[Fonte: {nome_fonte}]:\n{doc}\n"
        
    except Exception as e:
        print(f"ERRO RAG: {e}")
        return GenerateResponse(
            resposta_final=f"Erro no Banco de Dados: {str(e)}", 
            contexto_usado=[]
        )

    # 2. Prompt
    historico_str = "\n".join([f"{msg.role}: {msg.content}" for msg in request.historico])

    prompt = f"""
    Você é um assistente virtual especializado em apoiar cuidadores de idosos.
    
    DIRETRIZES:
    1. Use o CONTEXTO TÉCNICO abaixo como base.
    2. Se a resposta não estiver no contexto, diga que não sabe.
    3. Seja empático e claro.
    4. EMERGÊNCIA (dor no peito, desmaio, queda): Oriente ligar 192.

    CONTEXTO TÉCNICO:
    {contexto_texto}

    HISTÓRICO:
    {historico_str}

    USUÁRIO:
    {request.pergunta}
    """

    # 3. Geração (A CORREÇÃO PRINCIPAL ESTÁ AQUI)
    total_tokens = 0
    
    # Configuração usando os Tipos Oficiais (Mais robusto)
    config_seguranca = {
        HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
        HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE,
    }

    try:
        model = genai.GenerativeModel(MODELO_GENERATIVO)
        
        response = model.generate_content(
            prompt, 
            safety_settings=config_seguranca
        )
        
        # Tenta pegar o texto. Se foi bloqueado, o .text lança erro, então tratamos:
        try:
            resposta_final = response.text
        except ValueError:
            # Se cair aqui, foi o filtro de segurança mesmo com BLOCK_NONE
            print(f"Bloqueio: {response.prompt_feedback}")
            resposta_final = "Minha resposta foi bloqueada por segurança. Tente reformular."

        if response.usage_metadata:
            total_tokens = response.usage_metadata.total_token_count
            
    except Exception as e:
        print(f"ERRO GEMINI: {e}")
        resposta_final = f"Erro na API do Gemini: {str(e)}"

    return GenerateResponse(
        resposta_final=resposta_final,
        contexto_usado=contexto_itens,
        tokens_gastos=total_tokens
    )