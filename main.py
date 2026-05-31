import os
import gradio as gr
from langchain.chat_models import init_chat_model
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate

# define the "CHAT MODEL"
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY environment variable is missing!")

model = init_chat_model(
    "gemini-2.5-flash", model_provider="google_genai", api_key=GOOGLE_API_KEY
)

# define the "EMBEDDING MODEL"
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
)

# define the "VECTOR STORE"
vector_store = Chroma(
    collection_name="chroma_db",
    embedding_function=embeddings,
    persist_directory="./chrome_langchain_db",
)


def process_pdf(file):
    if file is None:
        return "No file uploaded."

    try:
        # pdf loader...
        loader = PyPDFLoader(file.name)
        loaded_document = loader.load()

        # text splitter...
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
        )
        chunks = text_splitter.split_documents(loaded_document)

        existing_data = vector_store.get()
        if existing_data and existing_data["ids"]:
            vector_store.delete(ids=existing_data["ids"])

        vector_store.add_documents(documents=chunks)
        return f"Successfully processes {len(chunks)} text chunks! You can now ask question."
    except Exception as e:
        return f"Error processing PDF: {str(e)}"


def answer_query(query):
    if not query.strip():
        return "Please enter a valid question."

    existing_ids = vector_store.get()["ids"]
    if not existing_ids:
        return "Please upload and process a PDF document first."

    docs = vector_store.similarity_search(query, k=3)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = ChatPromptTemplate.from_template("""
        You are an expert assistant. Answer the user's question based strictly on the provided context below.
        If the context doesn't contain the answer, say "I cannot find the answer in the provided document."
    
        Context:
        {context}
    
        Question: {question}
        Answer:
    """)

    messages = prompt.format_messages(context=context, question=query)
    response = model.invoke(messages)

    return response.content


with gr.Blocks(title="RAG Chatbot") as demo:
    gr.Markdown("🤖 RAG Chatbot with Gemini-2.5-Flash")
    gr.Markdown(
        "Uploade a PDF document, wait for processing, and then query its contents."
    )

    with gr.Row():
        with gr.Column(scale=1):
            file_input = gr.File(
                label="Upload your file here.", file_types=[".pdf"], type="filepath"
            )
            status_output = gr.Textbox(label="Processing Status", interactive=False)
            process_btn = gr.Button("Process Document", variant="primary")

        with gr.Column(scale=2):
            query_input = gr.Textbox(
                label="Ask a Question", placeholder="Type your question here..."
            )
            answer_output = gr.Textbox(label="Bot Answer", interactive=False, lines=6)
            submit_btn = gr.Button("Submit Query", variant="huggingface")

    process_btn.click(fn=process_pdf, inputs=file_input, outputs=[status_output])
    submit_btn.click(fn=answer_query, inputs=[query_input], outputs=[answer_output])


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=True)
