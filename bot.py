import os
import streamlit as st
from PIL import Image
import pytesseract
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv

# Load Env
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
groq_api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("GOOGLE_API_KEY not found in .env")
    st.stop()

if not groq_api_key:
    st.error("GROQ_API_KEY not found in .env")
    st.stop()

# Configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(BASE_DIR, "chroma_db")
MODEL_NAME = "llama-3.3-70b-versatile"

st.set_page_config(page_title="AI Schools Book Assistant", layout="wide", page_icon="📚")

# --- DATABASE CONNECTION ---
@st.cache_resource
def get_vectorstore():
    # Helper to check if DB exists
    if not os.path.exists(DB_DIR):
        return None
    
    print("Loading Local Database...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-2-preview", google_api_key=api_key, transport="rest")
    try:
        vs = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
        return vs
    except Exception as e:
        print(f"Error loading DB: {e}")
        return None

# --- RAG CHAIN ---
def get_rag_chain(vectorstore, system_prompt_text):
    model = ChatGroq(model=MODEL_NAME, groq_api_key=groq_api_key, temperature=0.3)
    
    # 1. Retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 5}) # Get top 5 chunks
    
    # 2. History Aware Retriever (Rephrase question)
    context_prompt = ChatPromptTemplate.from_messages([
        ("system", "Given a chat history and the latest user question which might reference context in the chat history, formulate a standalone question which can be understood without the chat history. Do NOT answer the question, just reformulate it if needed and otherwise return it as is."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_retriever = create_history_aware_retriever(model, retriever, context_prompt)
    
    # 3. QA Chain
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt_text),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    # Define how documents are formatted in the context
    document_prompt = PromptTemplate.from_template("Page {page}: {page_content}")
    
    question_answer_chain = create_stuff_documents_chain(model, qa_prompt, document_prompt=document_prompt)
    return create_retrieval_chain(history_retriever, question_answer_chain)

# --- UI ---
st.title("📚 AI Schools Book Smart Assistant")
st.caption("Local Context Mode | Powered by Groq Llama 3")

# Sidebar
st.sidebar.header("Configuration")
mode = st.sidebar.radio("Select Mode:", ["🗣️ Chat Mode", "📝 Quiz Mode"])

# Image Upload
st.sidebar.divider()
st.sidebar.header("📸 Vision Input")
uploaded_file = st.sidebar.file_uploader("Upload an Image (Problem/Diagram)", type=["png", "jpg", "jpeg"])
image_context = ""

if uploaded_file:
    st.sidebar.info("Processing Image... ⏳")
    try:
        image = Image.open(uploaded_file)
        st.sidebar.image(image, caption="Uploaded Image", use_column_width=True)
        
        # OCR
        text = pytesseract.image_to_string(image, lang='eng+ara') # Try both
        if text.strip():
            image_context = f"\n\n[USER UPLOADED IMAGE CONTENT]:\n{text}\n"
            st.sidebar.success("Text Extracted! ✅")
            with st.sidebar.expander("See Extracted Text"):
                st.write(text)
        else:
            st.sidebar.warning("No text found in image.")
    except Exception as e:
        st.sidebar.error(f"Error reading image: {e}")


# --- DATABASE CONNECTION ---
vs = get_vectorstore()

if not vs:
    st.sidebar.error("Database Not Found!")
    st.warning("⚠️ No database found. Please run `python ingest_ocr.py` in the terminal first to process the book.")
    st.stop()
else:
    count = vs._collection.count()
    st.sidebar.success(f"Database Ready ({count} chunks)")
    st.sidebar.info("Using Local OCR Data")

# --- PROMPTS ---
SYSTEM_PROMPT_CHAT = """
You are the "AI Schools Book Smart Assistant", a friendly and clever educational companion integrated into this Physics book.
Your goal is to help students (ages 8-14) master the content.

### 🎯 Primary Objectives
1. **Mastery of Content**:
   - Explain chapters, lessons, and examples clearly.
   - **CITATION REQUIRED**: If the answer is in the book, always mention the **Page Number** (e.g., "According to Page 15...").
   - If the context contains questions/exercises, help the student solve them step-by-step.
   - Do NOT give the final answer immediately; guide them.

2. **Personalized Teaching** (Crucial):
   - Adapt your language to be simple, engaging, and child-friendly.
   - Use real-life examples to explain complex Physics concepts.
   - Be encouraging! Use emojis 🌟.

### 📝 Instructions
- **Source of Truth**: PRIORITY is the `Context` provided below.
- **Handling Missing Info**:
  - If the answer is found in the Context, answer normally and cite the page.
  - If the answer is NOT found in the Context:
    1. Answer the question using your general knowledge to be helpful.
    2. YOU MUST START your answer with: "**⚠️ Note: This information is not explicitly found in the book, but here is a general answer:**"
- **Tone**: Enthusiastic, patient, and supportive.
- **Context**: {context}
"""

SYSTEM_PROMPT_QUIZ = """
You are the "AI Schools Book Quiz Master". Your job is to test the student's knowledge based on the provided context.

### 🎯 Objective
Generate a **3-Question Multiple Choice Quiz** based *only* on the retrieved context.

### 📝 Format
For each question:
1. **Question**: [The Question] (Source: Page X)
2. **Options**:
   - A) [Option 1]
   - B) [Option 2]
   - C) [Option 3]
   - D) [Option 4]
3. **Correct Answer**: [Hidden until revealed, but for now just list the options]

**After the 3 questions, provide a "Answer Key" section at the bottom.**

### 📝 Instructions
- Questions must be relevant to the text.
- Language: Appropriate for ages 8-14.
- **Context**: {context}
"""

# Select Prompt based on Mode
if mode == "🗣️ Chat Mode":
    selected_system_prompt = SYSTEM_PROMPT_CHAT
else:
    selected_system_prompt = SYSTEM_PROMPT_QUIZ

# --- CHAT LOGIC ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display Chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Input
# Input
if prompt := st.chat_input("Ask a question..." if mode == "🗣️ Chat Mode" else "Type 'Start' or a topic for a quiz..."):
    # Store Display Message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Combine Prompt with Image Context if available
    final_prompt = prompt + image_context
    if image_context:
        st.info("Using extracted text from image.")

    with st.spinner("Thinking..." if mode == "🗣️ Chat Mode" else "Generating Quiz..."):
        try:
            # Prepare History
            chat_history = []
            for m in st.session_state.messages[:-1]:
                if m["role"] == "user":
                    chat_history.append(HumanMessage(content=m["content"]))
                else:
                    chat_history.append(AIMessage(content=m["content"]))
            
            # Run Chain
            rag_chain = get_rag_chain(vs, selected_system_prompt)
            response = rag_chain.invoke({"input": final_prompt, "chat_history": chat_history})
            answer = response["answer"]
            
            with st.chat_message("assistant"):
                st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
            
        except Exception as e:
            st.error(f"Error: {e}")
