# =========================
# IMPORTS
# =========================
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from ibm_watsonx_ai.metanames import EmbedTextParamsMetaNames

from langchain_ibm import WatsonxLLM, WatsonxEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains import RetrievalQA

from langchain.agents import initialize_agent, AgentType
from langchain.tools import Tool
from langchain.memory import ConversationBufferMemory

import gradio as gr
import os
import logging
from dotenv import load_dotenv

import pytesseract
from PIL import Image

# =========================
# CONFIG
# =========================
load_dotenv()

API_KEY = os.getenv("WATSONX_APIKEY")
PROJECT_ID = os.getenv("WATSONX_PROJECT")
URL = os.getenv("WATSONX_URL")

logging.basicConfig(level=logging.INFO)

# =========================
# LLM (STABLE)
# =========================
def get_llm():
    return WatsonxLLM(
        model_id="meta-llama/llama-3-3-70b-instruct",
        url=URL,
        apikey=API_KEY,
        project_id=PROJECT_ID,
        params={
            GenParams.MAX_NEW_TOKENS: 200,
            GenParams.TEMPERATURE: 0,   # ✅ deterministic
        }
    )

# =========================
# EMBEDDINGS
# =========================
def get_embedding():
    return WatsonxEmbeddings(
        model_id="ibm/slate-125m-english-rtrvr-v2",
        url=URL,
        apikey=API_KEY,
        project_id=PROJECT_ID,
        params={
            EmbedTextParamsMetaNames.TRUNCATE_INPUT_TOKENS: 512
        }
    )

# =========================
# PDF LOADER
# =========================
def document_loader(file):
    loader = PyPDFLoader(file)
    data = loader.load()

    if not any(doc.page_content.strip() for doc in data):
        raise ValueError("Scanned PDF not supported")

    return data

# =========================
# TEXT SPLITTER (BETTER)
# =========================
def text_splitter(data):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )
    return splitter.split_documents(data)

# =========================
# VECTOR DB
# =========================
def vector_database(chunks):
    embedding_model = get_embedding()
    texts = [c.page_content for c in chunks]
    metadata = [c.metadata for c in chunks]
    return FAISS.from_texts(texts, embedding_model, metadatas=metadata)

# =========================
# RETRIEVER (STRONGER)
# =========================
def get_retriever(file):
    data = document_loader(file)
    chunks = text_splitter(data)
    vectordb = vector_database(chunks)
    return vectordb.as_retriever(search_kwargs={"k": 7})

# =========================
# OCR
# =========================
def extract_text_from_image(image_path):
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img)

        if not text.strip():
            return "No readable text found in image"

        return text

    except Exception as e:
        return f"OCR error: {str(e)}"

# =========================
# CREATE TOOLS
# =========================
def create_tools(file, image):

    llm = get_llm()
    tools = []

    # PDF TOOLS
    if file is not None:
        retriever = get_retriever(file)

        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever
        )

        # 🔥 STRICT QA
        def pdf_qa(query):

            strict_prompt = f"""
            Answer ONLY from the provided document.

            Rules:
            - Do NOT make up information
            - If answer is not present, say: "Not found in document"
            - Keep answer concise and accurate

            Question: {query}
            """

            result = qa_chain.invoke({"query": strict_prompt})
            return result["result"]

        # 🔥 CONTROLLED SUMMARY
        def pdf_summary(_):
            prompt = """
            Provide a clear summary of the document:
            - What is it about
            - Key topics
            - Important points

            Only use document content.
            """

            result = qa_chain.invoke({"query": prompt})
            return result["result"]

        tools.append(
            Tool(
                name="PDF QA Tool",
                func=pdf_qa,
                description="Use ONLY for answering questions from PDF"
            )
        )

        tools.append(
            Tool(
                name="PDF Summary Tool",
                func=pdf_summary,
                description="Use ONLY for summarizing PDF"
            )
        )

    # IMAGE TOOL
    if image is not None:
        def image_tool(_):
            text = extract_text_from_image(image)
            return f"Extracted text:\n{text}"

        tools.append(
            Tool(
                name="Image Tool",
                func=image_tool,
                description="Use ONLY for extracting text from image"
            )
        )

    return tools, llm

# =========================
# MAIN FUNCTION
# =========================
def retriever_qa(file, image, query):

    if file is None and image is None:
        return "Please upload a PDF or an image"

    if not query.strip():
        return "Please enter a question"

    try:
        tools, llm = create_tools(file, image)

        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )

        agent = initialize_agent(
            tools=tools,
            llm=llm,
            agent=AgentType.CHAT_CONVERSATIONAL_REACT_DESCRIPTION,
            memory=memory,
            verbose=True,
            handle_parsing_errors=True
        )

        return agent.run(query)

    except Exception as e:
        return f"Error: {str(e)}"

# =========================
# UI
# =========================
app = gr.Interface(
    fn=retriever_qa,
    inputs=[
        gr.File(label="Upload PDF", file_types=[".pdf"], type="filepath"),
        gr.Image(type="filepath", label="Upload Image"),
        gr.Textbox(label="Ask your question")
    ],
    outputs=gr.Textbox(label="Answer"),
    title="DocuQuery — Search. Understand. Instantly.",
    description="Multimodal Agentic AI system for PDF and Image understanding"
)

# =========================
# RUN
# =========================
if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)