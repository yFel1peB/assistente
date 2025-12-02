import os
import fitz  # PyMuPDF
from tabula.io import read_pdf
import pandas as pd
import re
import numpy as np
import google.generativeai as genai
import chromadb
from dotenv import load_dotenv

load_dotenv()

print("--- INICIANDO INGESTÃO (APENAS GUIAS DE SAÚDE) ---")

# 1. CONFIGURAÇÕES
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("API_KEY não encontrada.")
genai.configure(api_key=API_KEY)

PASTA_MANUAIS = "manuais" 
ARQUIVOS_PDF = [os.path.join(PASTA_MANUAIS, f) for f in os.listdir(PASTA_MANUAIS) if f.lower().endswith('.pdf')]

# 2. REGRAS ESPECÍFICAS POR ARQUIVO
def obter_paginas_ignoradas(nome_arquivo):
    nome = nome_arquivo.lower()
    
    # Guia Novo (2023) - Pula capa, ficha e sumário longo
    if "guia_cuidados_pessoa_idosa" in nome: 
        return {1, 2, 3, 4, 5, 6} 
        
    # Guia Antigo (2008) - Pula capa e sumário curto
    elif "guia_pratico_cuidador" in nome: 
        return {1, 2, 3, 4}
        
    return {} 

# 3. FUNÇÕES DE LIMPEZA E CHUNKING

def extrair_dados_pdf(caminho_pdf):
    texto_por_pagina = {}
    nome_arquivo = os.path.basename(caminho_pdf)
    paginas_a_pular = obter_paginas_ignoradas(nome_arquivo)
    
    print(f"\nLendo: {nome_arquivo} (Pulando págs: {paginas_a_pular})...")
    
    try:
        with fitz.open(caminho_pdf) as doc:
            for num, pagina in enumerate(doc, start=1):
                if num in paginas_a_pular:
                    continue
                texto_por_pagina[num] = pagina.get_text()
        return texto_por_pagina
    except Exception as e:
        print(f"Erro ao ler PDF: {e}")
        return {}

def limpar_texto_agressivamente(texto, nome_arquivo):
    """
    Remove cabeçalhos e rodapés específicos de cada guia.
    """
    nome = nome_arquivo.lower()
    
    # Limpeza Específica para o Guia Novo (2023)
    if "guia_cuidados" in nome:
        texto = re.sub(r'GUIA DE CUIDADOS COM A PESSOA IDOSA', '', texto, flags=re.IGNORECASE)
        texto = re.sub(r'MINISTÉRIO DA SAÚDE', '', texto, flags=re.IGNORECASE)
        texto = re.sub(r'Secretaria de Atenção Primária à Saúde', '', texto, flags=re.IGNORECASE)
        texto = re.sub(r'Departamento de Gestão do Cuidado Integral', '', texto, flags=re.IGNORECASE)
    
    # Limpeza Específica para o Guia Antigo (2008)
    elif "guia_pratico" in nome:
        texto = re.sub(r'Guia Prático do Cuidador', '', texto, flags=re.IGNORECASE)
        texto = re.sub(r'Série A\. Normas e Manuais Técnicos', '', texto, flags=re.IGNORECASE)
        texto = re.sub(r'Brasília - DF', '', texto, flags=re.IGNORECASE)

    # Limpezas Genéricas (Valem para ambos)
    texto = re.sub(r'\.{5,}', ' ', texto) # Remove linhas pontilhadas de sumário
    texto = re.sub(r'\n\s*\d+\s*$', '', texto) # Remove numeração de página solta
    texto = re.sub(r'\n\s*\n', '\n\n', texto) # Remove excesso de quebras
    texto = re.sub(r' +', ' ', texto) # Remove espaços duplos
    
    return texto.strip()

def chunking_hierarquico(texto):
    """
    Quebra inteligente baseada na estrutura dos dois guias.
    """
    chunks = []
    
    # REGEX HÍBRIDO PARA OS DOIS MANUAIS:
    # 1. "MÓDULO X" -> Estrutura do Guia 2023
    # 2. "10.1 Título" -> Subtópicos de ambos
    # 3. "10 Título" -> Tópicos principais do Guia 2008 (Ex: "10 Cuidados", "11 Alimentação")
    padrao_topicos = r'\n(?=MÓDULO\s+\d+|^\d+\.\d+\s+|^\d+\.\d+\.\d+\s+|^\d+\s+[A-ZÀ-Ú][a-zçãõâêô])'
    
    secoes = re.split(padrao_topicos, texto, flags=re.MULTILINE)
    
    for secao in secoes:
        secao = secao.strip()
        # Ignora pedaços muito pequenos (lixo de OCR ou rodapé)
        if not secao or len(secao) < 30: continue 
        
        # Se o chunk for muito grande (> 1000 caracteres), quebra em parágrafos
        if len(secao) > 1000:
            paragrafos = secao.split('\n\n')
            temp_chunk = ""
            for p in paragrafos:
                if len(temp_chunk) + len(p) <= 1000: 
                    temp_chunk += "\n\n" + p
                else:
                    if temp_chunk: chunks.append(temp_chunk.strip())
                    temp_chunk = p
            if temp_chunk: chunks.append(temp_chunk.strip())
        else:
            chunks.append(secao)
    return chunks

# 3. PROCESSAMENTO GERAL

lista_geral_de_chunks = []

for pdf_path in ARQUIVOS_PDF:
    fonte = os.path.basename(pdf_path)
    texto_por_pagina = extrair_dados_pdf(pdf_path)
    
    texto_completo = ""
    for num, pag_texto in texto_por_pagina.items():
        limpo = limpar_texto_agressivamente(pag_texto, fonte)
        if limpo:
            texto_completo += "\n" + limpo
            
    novos_chunks = chunking_hierarquico(texto_completo)
    print(f" -> '{fonte}': {len(novos_chunks)} chunks gerados.")
    
    for c in novos_chunks:
        lista_geral_de_chunks.append({
            "conteudo": c,
            "fonte": fonte
        })

# Cria DataFrame
df = pd.DataFrame(lista_geral_de_chunks)

if not df.empty:
    print(f"\nTotal de chunks no banco: {len(df)}")
    
    print("Gerando Embeddings (isso pode demorar um pouco)...")
    embeddings = []
    batch_size = 30 # Batch seguro
    conteudo_list = df['conteudo'].tolist()
    
    for i in range(0, len(conteudo_list), batch_size):
        batch = conteudo_list[i:i+batch_size]
        try:
            # Usando modelo de embedding otimizado para retrieval
            response = genai.embed_content(
                model="models/text-embedding-004",
                content=batch,
                task_type="RETRIEVAL_DOCUMENT"
            )
            embeddings.extend(response['embedding'])
        except Exception as e:
            print(f"Erro no lote {i}: {e}")
            embeddings.extend([[]] * len(batch))
            
    df['embedding'] = embeddings
    df = df[df['embedding'].apply(len) > 0]

    # 4. SALVAR NO CHROMA
    print("\nAtualizando ChromaDB...")
    client = chromadb.PersistentClient(path="chroma_db")
    
    try:
        client.delete_collection(name="guia_cuidador")
        print("Base anterior limpa.")
    except:
        pass
        
    collection = client.create_collection(name="guia_cuidador")
    
    collection.add(
        ids=[f"id_{i}" for i in range(len(df))],
        embeddings=df['embedding'].tolist(),
        documents=df['conteudo'].tolist(),
        metadatas=df.drop(columns=['embedding', 'conteudo']).to_dict('records')
    )
    
    print("\n--- SUCESSO! Guias de Saúde (2008 e 2023) ingeridos. ---")
else:
    print("Nenhum PDF válido encontrado na pasta 'manuais'.")