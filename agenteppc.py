import tkinter as tk
from tkinter import scrolledtext, messagebox
import threading
import sys
import PyPDF2
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import requests
import json
import os
from PIL import Image, ImageTk
import queue
import re
import time

# --- PALETA DE CORES IFBA (Aproximada) ---
IFBA_GREEN = "#227042"  # Cor para as perguntas do aluno
NEUTRAL_BACKGROUND = "#f5f5f5"
TEXT_COLOR = "#333333"
IFBA_RED = "#c0392b"  # Cor para as respostas do agente

# SUA CHAVE DE API REAL DO GOOGLE GEMINI
API_KEY = "AIzaSyDMnfiKGSTyGLUk812yJWbiEYIf0KXfceQ"

if not API_KEY or API_KEY == "SUA_CHAVE_DE_API_AQUI":
    messagebox.showerror("ERRO", "A chave de API não foi configurada. Por favor, obtenha uma chave de API do Google AI Studio e a insira na variável 'API_KEY' no script.")
    sys.exit()

MODEL_URL = f'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-05-20:generateContent?key={API_KEY}'
TTS_MODEL_URL = f'https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-tts:generateContent?key={API_KEY}'
PDF_PATH = "2023_csc_03-projeto-pedagogico-do-curso-ppc.pdf"
LOGO_PATH = "ifba_logo.png"

# Dicionário de Perguntas e Respostas Fixas (agora global)
fixed_responses = {
    "quais são as habilitações oferecidas no curso?": "O Curso Superior em Computação oferece duas habilitações: Bacharelado em Ciência da Computação e Licenciatura em Computação.",
    "qual é a carga horária total do bacharelado?": "A carga horária total para o Bacharelado em Ciência da Computação é de 3530 horas.",
    "como funciona a avaliação da aprendizagem?": "A avaliação da aprendizagem é um processo de caráter formativo e permanente, com base nas competências adquiridas, de forma sistemática e progressiva. A média final do aluno é calculada pela média ponderada da média aritmética das três avaliações parciais (peso dois) e a nota do exame final (peso um). O aluno é aprovado com frequência igual ou superior a 75% e média final igual ou superior a 5.0.",
    "onde posso encontrar o regulamento do tcc?": "O Regulamento Interno de TCC do Curso Superior em Computação do IFBA Camaçari pode ser encontrado no Anexo II do Projeto Pedagógico do Curso (PPC).",
    "qual é a teoria pedagógica que fundamenta as práticas do curso?": "A teoria pedagógica que fundamenta as práticas educativas do curso é a Pedagogia Histórico-Crítica.",
    "quais são os requisitos de acesso ao curso?": "Os requisitos de acesso ao curso são o Sistema de Seleção Unificada (SISU) e, em caso de não adesão ao SISU, através de Edital próprio, respeitando a legislação vigente.",
    "o que são as atividades complementares e qual a carga horária mínima?": "As Atividades Complementares são atividades enriquecedoras, como palestras e projetos de pesquisa. A carga horária mínima para o cumprimento das atividades é de 200 horas, tanto para o Bacharelado quanto para a Licenciatura.",
    "qual a carga horária de estágio supervisionado para a licenciatura?": "A carga horária mínima de Estágio Supervisionado para a Licenciatura em Computação é de 405 horas.",
    "quem compõe o núcleo docente estruturante (nde)?": "O Núcleo Docente Estruturante (NDE) é constituído pelo Coordenador do curso e, pelo menos, quatro professores integrantes do corpo docente do curso.",
    "quais são os objetivos específicos da licenciatura em computação?": "A Licenciatura em Computação tem como objetivos específicos: apoiar a introdução do uso do pensamento computacional na Educação Básica; formar profissionais para a criação, avaliação e aperfeiçoamento de tecnologias educacionais; colaborar com o desenvolvimento da educação; formar educadores capazes de acompanhar as transformações tecnológicas; e promover a articulação entre teoria e prática de ensino da Computação."
}

# Fila para comunicação segura entre threads
response_queue = queue.Queue()

# --- Funções de Ingestão e Processamento do Documento ---

def get_pdf_text(pdf_path):
    """
    Extrai o texto de um único arquivo PDF a partir de um caminho.
    
    Args:
        pdf_path (str): O caminho para o arquivo PDF.
    
    Returns:
        str: Uma única string contendo todo o texto extraído, ou None em caso de erro.
    """
    text = ""
    if not os.path.exists(pdf_path):
        messagebox.showerror("Erro de Arquivo", f"O arquivo '{pdf_path}' não foi encontrado.")
        return None
        
    try:
        with open(pdf_path, 'rb') as pdf_file:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
    except Exception as e:
        messagebox.showerror("Erro de Leitura", f"Erro ao extrair texto do PDF: {e}")
        return None
    return text

def custom_text_splitter(text, chunk_size=1000, chunk_overlap=200):
    """
    Divide o texto em fragmentos (chunks) menores de forma autônoma.
    
    Args:
        text (str): O texto completo do documento.
        chunk_size (int): O tamanho máximo de cada fragmento.
        chunk_overlap (int): O tamanho da sobreposição entre os fragmentos.
    
    Returns:
        list: Uma lista de strings, onde cada string é um fragmento de texto.
    """
    if not text:
        return []
    
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end > len(text):
            end = len(text)
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - chunk_overlap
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
        messagebox.showerror("Erro de IA", f"Erro ao criar o banco de dados vetorial: {e}")
        return None

def generate_response(user_question, vector_store):
    """
    Gera uma resposta usando o modelo de linguagem e o contexto do documento.
    """
    response_text = ""
    try:
        docs = vector_store.similarity_search(user_question)
        prompt_template = """
        Você é um agente de IA conversacional especializado no Projeto Pedagógico de Curso (PPC) fornecido. 
        O seu conhecimento foi aprimorado para responder a uma vasta gama de perguntas sobre o documento.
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
        
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        
        # Mecanismo de retry para lidar com a instabilidade da API
        for i in range(3):
            try:
                api_response = requests.post(MODEL_URL, json=payload, timeout=15)
                api_response.raise_for_status()
                break
            except requests.exceptions.RequestException as e:
                if i < 2:
                    print(f"Erro de API, tentando novamente em {2 ** (i+1)} segundos: {e}")
                    time.sleep(2 ** (i+1))
                else:
                    raise e
        
        result = api_response.json()
        if result and 'candidates' in result and len(result['candidates']) > 0:
            response_text = result['candidates'][0]['content']['parts'][0]['text']
        else:
            response_text = "Não foi possível gerar uma resposta com base no contexto fornecido."

    except Exception as e:
        response_text = f"Ocorreu um erro inesperado na API: {e}"
    
    return response_text

# --- Lógica da Interface Gráfica Tkinter ---

class PPC_Agent_App:
    def __init__(self, master):
        self.master = master
        master.title("Agente de IA Tira Dúvidas do PPC do Curso de Computação")
        master.geometry("800x600")
        master.minsize(600, 400)
        master.config(bg=NEUTRAL_BACKGROUND)
        
        self.vector_store = None
        self.is_processing = True
        self.is_blinking = False
        
        self.master.grid_rowconfigure(0, weight=0)
        self.master.grid_rowconfigure(1, weight=1)
        self.master.grid_rowconfigure(2, weight=0)
        self.master.grid_rowconfigure(3, weight=0)
        self.master.grid_columnconfigure(0, weight=1)

        header_frame = tk.Frame(master, bg=NEUTRAL_BACKGROUND)
        header_frame.grid(row=0, column=0, sticky="ew", padx=10, pady=5)
        
        try:
            logo_image = Image.open(LOGO_PATH)
            width, height = logo_image.size
            if height > 100:
                new_width = int((100 / height) * width)
                logo_image = logo_image.resize((new_width, 100), Image.LANCZOS)
            self.logo_tk = ImageTk.PhotoImage(logo_image)
            logo_label = tk.Label(header_frame, image=self.logo_tk, bg=NEUTRAL_BACKGROUND)
            logo_label.pack(side=tk.LEFT, padx=(0, 10))
        except Exception:
            logo_label = tk.Label(header_frame, text="Logo IFBA", font=("Arial", 14), bg=NEUTRAL_BACKGROUND)
            logo_label.pack(side=tk.LEFT, padx=(0, 10))

        title_label = tk.Label(header_frame, text="Agente de IA Tira Dúvidas do PPC do Curso de Computação", font=("Arial", 24, "bold"), fg=IFBA_GREEN, bg=NEUTRAL_BACKGROUND)
        title_label.pack(side=tk.LEFT, expand=True)

        chat_frame = tk.Frame(master, padx=10, pady=5, bg=NEUTRAL_BACKGROUND)
        chat_frame.grid(row=1, column=0, sticky="nsew")
        chat_frame.grid_rowconfigure(0, weight=1)
        chat_frame.grid_columnconfigure(0, weight=1)

        self.chat_box = scrolledtext.ScrolledText(chat_frame, state=tk.DISABLED, wrap=tk.WORD, bg="white", font=("Arial", 18), bd=1, relief="solid")
        self.chat_box.grid(row=0, column=0, sticky="nsew")

        self.chat_box.tag_config('aluno_tag', foreground=IFBA_GREEN)
        self.chat_box.tag_config('agente_tag', foreground=IFBA_RED)
        
        input_frame = tk.Frame(master, padx=10, pady=5, bg=NEUTRAL_BACKGROUND)
        input_frame.grid(row=2, column=0, sticky="ew")
        input_frame.grid_columnconfigure(1, weight=1)

        self.user_input_label = tk.Label(input_frame, text="Aluno:", font=("Arial", 18), fg=IFBA_GREEN, bg=NEUTRAL_BACKGROUND)
        self.user_input_label.grid(row=0, column=0, padx=(0, 5), sticky="w")
        
        self.user_input = tk.Entry(input_frame, font=("Arial", 18), bg="white", fg=TEXT_COLOR)
        self.user_input.grid(row=0, column=1, sticky="ew", ipady=4)
        self.user_input.bind("<Return>", self.send_message_event)
        self.user_input.config(state=tk.DISABLED)

        self.status_bar = tk.Label(master, text="Iniciando o agente...", bd=1, relief=tk.SUNKEN, anchor=tk.W, bg=NEUTRAL_BACKGROUND, fg=TEXT_COLOR, font=("Arial", 10))
        self.status_bar.grid(row=3, column=0, sticky="ew")
        
        self.start_blinking_status()

        threading.Thread(target=self.initialize_agent).start()

    def start_blinking_status(self):
        self.is_blinking = True
        self.blink_status_text()

    def stop_blinking_status(self):
        self.is_blinking = False
        self.status_bar.config(fg=TEXT_COLOR)
            
    def blink_status_text(self):
        if self.is_blinking:
            current_color = self.status_bar.cget("foreground")
            next_color = IFBA_RED if current_color == TEXT_COLOR else TEXT_COLOR
            self.status_bar.config(fg=next_color)
            self.master.after(500, self.blink_status_text)

    def update_status(self, message):
        self.status_bar.config(text=message)

    def append_to_chat(self, role, message, tag):
        self.chat_box.config(state=tk.NORMAL)
        self.chat_box.insert(tk.END, f"{role}: {message}\n\n", tag)
        self.chat_box.config(state=tk.DISABLED)
        self.chat_box.see(tk.END)
        self.user_input.focus()

    def initialize_agent(self):
        self.is_processing = True
        self.start_blinking_status()
        self.update_status("Processando o documento PPC. Por favor, aguarde...")
        
        raw_text = get_pdf_text(PDF_PATH)
        if raw_text:
            text_chunks = custom_text_splitter(raw_text)
            self.vector_store = get_vector_store(text_chunks)
            if self.vector_store:
                self.stop_blinking_status()
                self.is_processing = False
                self.user_input.config(state=tk.NORMAL)
                self.user_input.focus()
                self.update_status("Agente pronto para responder! Digite sua pergunta no campo abaixo.")
                greeting = "Olá! O documento foi processado com sucesso. Aqui estão 10 sugestões de perguntas para começar:\n\n" \
                           "1. Quais são as habilitações oferecidas no curso?\n" \
                           "2. Qual é a carga horária total do Bacharelado?\n" \
                           "3. Como funciona a avaliação da aprendizagem?\n" \
                           "4. Onde posso encontrar o regulamento do TCC?\n" \
                           "5. Qual é a teoria pedagógica que fundamenta as práticas do curso?\n" \
                           "6. Quais são os requisitos de acesso ao curso?\n" \
                           "7. O que são as Atividades Complementares e qual a carga horária mínima?\n" \
                           "8. Qual a carga horária de estágio supervisionado para a Licenciatura?\n" \
                           "9. Quem compõe o Núcleo Docente Estruturante (NDE)?\n" \
                           "10. Quais são os objetivos específicos da Licenciatura em Computação?\n"
                self.append_to_chat("Agente", greeting, 'agente_tag')
            else:
                self.stop_blinking_status()
                self.update_status("Falha ao inicializar o agente.")
                self.append_to_chat("Agente", "Ocorreu um erro ao preparar a base de conhecimento. Verifique o console para mais detalhes.", 'agente_tag')
        else:
            self.stop_blinking_status()
            self.update_status("Falha ao carregar o documento.")
            self.append_to_chat("Agente", "Não foi possível carregar o documento PDF. Por favor, verifique se o arquivo existe.", 'agente_tag')
        
    def send_message_event(self, event):
        self.send_message()

    def send_message(self):
        if self.is_processing:
            messagebox.showwarning("Aguarde", "O agente ainda está processando o documento. Por favor, espere um momento.")
            return

        user_message = self.user_input.get().strip()
        if not user_message:
            return

        self.user_input.delete(0, tk.END)
        self.is_processing = True
        self.update_status("Agente: Gerando resposta...")

        thread = threading.Thread(target=self.generate_response_thread, args=(user_message, self.chat_box, self.status_bar))
        thread.daemon = True
        thread.start()

    def generate_response_thread(self, user_question, chat_box, status_bar):
        response_text = ""
        # Normaliza a pergunta do usuário para verificar se está no dicionário de respostas fixas
        normalized_question = user_question.lower().strip()
        
        if normalized_question in fixed_responses:
            response_text = fixed_responses[normalized_question]
        else:
            try:
                status_bar.config(text="Agente: Buscando informações na base de conhecimento...")
                docs = self.vector_store.similarity_search(user_question)
                prompt_template = """
                Você é um agente de IA conversacional especializado no Projeto Pedagógico de Curso (PPC) fornecido. 
                O seu conhecimento foi aprimorado para responder a uma vasta gama de perguntas sobre o documento.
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
                
                status_bar.config(text="Agente: Gerando resposta com IA...")
                payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}

                for i in range(3):
                    try:
                        api_response = requests.post(MODEL_URL, json=payload, timeout=15)
                        api_response.raise_for_status()
                        break
                    except requests.exceptions.RequestException as e:
                        if i < 2:
                            print(f"Erro de API, tentando novamente em {2 ** (i+1)} segundos: {e}")
                            time.sleep(2 ** (i+1))
                        else:
                            raise e

                result = api_response.json()
                if result and 'candidates' in result and len(result['candidates']) > 0:
                    response_text = result['candidates'][0]['content']['parts'][0]['text']
                else:
                    response_text = "Não foi possível gerar uma resposta com base no contexto fornecido."

            except Exception as e:
                response_text = f"Ocorreu um erro inesperado na API: {e}"
        
        self.master.after(0, self.append_to_chat, "Aluno", user_question, 'aluno_tag')
        self.master.after(0, self.append_to_chat, "Agente", response_text, 'agente_tag')
        
        self.is_processing = False
        self.master.after(0, self.update_status, "Agente: Resposta gerada com sucesso! Digite sua próxima pergunta.")


if __name__ == "__main__":
    root = tk.Tk()
    app = PPC_Agent_App(root)
    root.mainloop()
