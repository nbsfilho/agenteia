import sys
import PyPDF2
from langchain_community.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import requests
import json

# Variável global para armazenar o URL do modelo
MODEL_URL = 'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent?key='
API_KEY = "" # A chave da API será fornecida pelo ambiente

def get_pdf_text(pdf_path):
    """
    Extrai o texto de um único arquivo PDF.
    
    Args:
        pdf_path (str): O caminho para o arquivo PDF.
    
    Returns:
        str: Uma única string contendo todo o texto extraído.
    """
    text = ""
    try:
        with open(pdf_path, 'rb') as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
    except FileNotFoundError:
        print(f"Erro: O arquivo '{pdf_path}' não foi encontrado.")
        return None
    except Exception as e:
        print(f"Erro ao extrair texto do PDF: {e}")
        return None
    return text

def get_text_chunks(text):
    """
    Divide o texto em fragmentos (chunks) menores para processamento.
    
    Args:
        text (str): O texto completo do documento.
    
    Returns:
        list: Uma lista de strings, onde cada string é um fragmento de texto.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks

def get_vector_store(text_chunks):
    """
    Cria um banco de dados vetorial a partir de fragmentos de texto.
    
    Args:
        text_chunks (list): Uma lista de fragmentos de texto.
    
    Returns:
        FAISS.vectorstore: O banco de dados vetorial criado.
    """
    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vector_store = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
        return vector_store
    except Exception as e:
        print(f"Erro ao criar o banco de dados vetorial: {e}")
        return None

def generate_response(user_question, vector_store):
    """
    Gera uma resposta usando o modelo de linguagem e o contexto do documento.
    
    Args:
        user_question (str): A pergunta do usuário.
        vector_store: O banco de dados vetorial com os embeddings do PPC.
    
    Returns:
        str: A resposta gerada pelo modelo.
    """
    try:
        # Recupera os documentos mais relevantes para a pergunta
        docs = vector_store.similarity_search(user_question)
        
        # Constrói o prompt com a pergunta e o contexto
        prompt_template = """
        Você é um agente de IA conversacional especializado no Projeto Pedagógico de Curso (PPC) fornecido. 
        Sua tarefa é responder a perguntas de alunos de forma clara, concisa e precisa.
        Use apenas o contexto recuperado do documento para gerar a resposta. 
        Se a pergunta não puder ser respondida com base no contexto, responda que você não possui a informação. 
        Não invente informações.
        
        Contexto do PPC:
        {context}
        
        Pergunta do aluno:
        {question}
        
        Resposta:
        """
        
        context = " ".join([doc.page_content for doc in docs])
        prompt = prompt_template.format(context=context, question=user_question)
        
        # Prepara o payload para a chamada da API
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": prompt}]
                }
            ]
        }
        
        # Realiza a chamada à API do modelo de linguagem
        api_response = requests.post(MODEL_URL, json=payload)
        api_response.raise_for_status()  # Lança um erro para códigos de status HTTP ruins
        
        result = api_response.json()
        
        # Extrai o texto da resposta
        if result and 'candidates' in result and len(result['candidates']) > 0 and \
           'content' in result['candidates'][0] and 'parts' in result['candidates'][0]['content'] and \
           len(result['candidates'][0]['content']['parts']) > 0:
            return result['candidates'][0]['content']['parts'][0]['text']
        else:
            return "Não foi possível gerar uma resposta com base no contexto fornecido."

    except requests.exceptions.RequestException as e:
        print(f"Erro na comunicação com a API: {e}")
        return "Ocorreu um erro ao tentar gerar a resposta. Por favor, tente novamente."
    except Exception as e:
        print(f"Ocorreu um erro inesperado: {e}")
        return "Ocorreu um erro inesperado. Por favor, tente novamente."

def main():
    if len(sys.argv) < 3:
        print("Uso: python ai_ppc_cli_agent.py <caminho_do_pdf> \"<sua_pergunta>\"")
        print("Exemplo: python ai_ppc_cli_agent.py \"2023_csc_03-projeto-pedagogico-do-curso-ppc.pdf\" \"Qual é a carga horária total do Bacharelado?\"")
        return
    
    pdf_path = sys.argv[1]
    user_question = sys.argv[2]
    
    print(f"Processando o documento '{pdf_path}'...")
    raw_text = get_pdf_text(pdf_path)
    if not raw_text:
        return

    text_chunks = get_text_chunks(raw_text)
    vector_store = get_vector_store(text_chunks)
    
    if not vector_store:
        return
    
    print("Documento processado. Gerando resposta para a sua pergunta...")
    response = generate_response(user_question, vector_store)
    
    print("\n--- Resposta ---")
    print(response)

if __name__ == "__main__":
    main()
