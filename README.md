## 🚀 Live Demo
[Try Alchie GenX](https://alchie-genx-uskyqexvtq3uvjj4y9uopz.streamlit.app/)


# Alchie GenX
### Your Personal AI Workspace

Alchie GenX is a multi-mode AI assistant built with Python and Streamlit. It uses Groq-powered Large Language Models (LLMs), Sentence Transformers, FAISS vector search, and Retrieval-Augmented Generation (RAG) to provide AI conversations, learning assistance, coding help, writing support, and PDF-based question answering.

The project combines a general-purpose AI assistant with document-based knowledge retrieval so users can interact with AI normally and also ask questions about uploaded PDF documents.

---

## 1. Project Overview

Alchie GenX provides four AI workspace modes:

| Mode | Purpose |
|---|---|
| General Chat | General questions, discussions, and everyday assistance |
| Study Mode | Learning concepts and retrieving information from built-in knowledge |
| Coding Assistant | Programming explanations, debugging guidance, and coding assistance |
| Writing Assistant | Writing, rewriting, and improving content |

### Main Features

- Multi-mode AI assistant.
- Groq API integration.
- Large Language Model (LLM) response generation.
- PDF upload with multiple-file support.
- PDF text extraction using PyPDF.
- Text chunking with overlapping sections.
- Text embeddings using Sentence Transformers.
- FAISS-based semantic retrieval.
- Retrieval-Augmented Generation (RAG).
- PDF summarization.
- PDF-based question answering.
- Built-in knowledge documents.
- Conversation history within the current session.
- Previous conversation access.
- Helpful and unhelpful response feedback.
- Premium dark-themed Streamlit interface.

---

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Web application and user interface |
| Groq API | Cloud-based LLM inference |
| GPT-OSS 120B | Language model used for response generation |
| Sentence Transformers | Converts text into numerical embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS CPU | Vector similarity search |
| NumPy | Numerical and vector operations |
| PyPDF | Extracts text from PDF files |
| python-dotenv | Loads environment variables |
| PyTorch | Deep learning framework supporting model execution |
| Scikit-learn | Machine learning utilities |
| LangChain | LLM workflow and integration framework |
| Jupyter Notebook | Experimentation and development |

### Models Used

**Language Model**

`openai/gpt-oss-120b`

Used through the Groq API to generate conversational responses.

**Embedding Model**

`all-MiniLM-L6-v2`

Used to convert text and user questions into numerical vector representations.

---

## 3. Project Architecture

The main application follows this workflow:

```text
                  USER
                    |
                    v
             STREAMLIT UI
                    |
                    v
              SELECT MODE
                    |
          +---------+----------+
          |         |          |
          v         v          v
       GENERAL    STUDY     CODING /
        CHAT      MODE       WRITING
          |         |
          |         v
          |    KNOWLEDGE
          |    RETRIEVAL
          |         |
          |         v
          |    EMBEDDINGS
          |         |
          |         v
          |      FAISS
          |         |
          +---------+
                    |
                    v
              GROQ API
                    |
                    v
               LLM MODEL
                    |
                    v
              AI RESPONSE
                    |
                    v
              CHAT DISPLAY
```

### PDF Processing Workflow

```text
        PDF UPLOAD
             |
             v
       PDF READER
             |
             v
       TEXT EXTRACTION
             |
             v
       TEXT CHUNKING
             |
             v
       TEXT EMBEDDINGS
             |
             v
       VECTOR STORAGE
             |
             v
       USER QUESTION
             |
             v
     QUESTION EMBEDDING
             |
             v
       FAISS RETRIEVAL
             |
             v
      TOP 4 RESULTS
             |
             v
     RETRIEVED CONTEXT
             |
             v
          GROQ LLM
             |
             v
       FINAL ANSWER
```

---

## 4. Understanding RAG

### What is RAG?

RAG stands for Retrieval-Augmented Generation.

It is an AI architecture that combines two processes:

1. Retrieval: Finding relevant information from an available knowledge source.
2. Generation: Using a Large Language Model to generate an answer using the retrieved information.

### Why is RAG used?

A normal LLM generates responses based primarily on its learned knowledge and the information supplied in the prompt.

RAG allows an application to retrieve relevant external information and provide it to the LLM as additional context.

In Alchie GenX, RAG is used for retrieving relevant information from built-in knowledge documents and uploaded PDFs.

### RAG in Alchie GenX

1. User uploads a PDF.
2. Application extracts the PDF text.
3. Extracted text is divided into chunks.
4. Each chunk is converted into an embedding.
5. User asks a question.
6. The question is converted into an embedding.
7. FAISS retrieves the most relevant chunks.
8. Retrieved information is passed to the Groq model.
9. The model generates an answer using the supplied context.

---

## 5. Important Technical Concepts

This section is designed as a revision guide for understanding the technologies used in the project.

### 5.1 Artificial Intelligence (AI)

Artificial Intelligence is a branch of computer science that focuses on creating systems capable of performing tasks that normally require human intelligence.

Examples:
- Chatbots
- Speech recognition
- Computer vision
- Language translation
- Recommendation systems

### 5.2 Large Language Model (LLM)

An LLM is a machine learning model trained on large amounts of text data.

It can:
- Understand natural language.
- Generate text.
- Answer questions.
- Summarize documents.
- Explain programming concepts.

Alchie GenX uses GPT-OSS 120B through the Groq API.

### 5.3 Prompt Engineering

Prompt Engineering is the process of designing instructions that guide an AI model toward a useful response.

In Alchie GenX:
- Different modes have different instructions.
- User questions are sent as prompts.
- Retrieved document context can be included in prompts.
- Chat history provides conversational context.

### 5.4 Embeddings

An embedding is a numerical representation of text in vector form.

Example:

```text
Text:
"Artificial Intelligence"

       |
       v

Embedding Model

       |
       v

Numerical Vector:
[0.12, -0.34, 0.56, ...]
```

Similar meanings can have nearby vector representations.

Embeddings make semantic search possible.

### 5.5 Sentence Transformers

Sentence Transformers is a Python library used to generate meaningful vector representations of sentences and text.

Alchie GenX uses:

`all-MiniLM-L6-v2`

It converts PDF chunks, built-in documents, and user questions into embeddings.

### 5.6 Vector Database and FAISS

FAISS stands for Facebook AI Similarity Search.

It is a library used for efficient similarity search over numerical vectors.

In Alchie GenX:
- Document embeddings are prepared.
- FAISS creates an `IndexFlatIP` index.
- The question embedding is searched against the available vectors.
- The most relevant results are returned.

Note: FAISS is a vector search library, not a persistent database in this implementation.

### 5.7 Semantic Search

Semantic Search finds information based on meaning rather than only matching exact keywords.

Example:

Question:
"How do machines learn?"

A semantic search system may retrieve a document containing:
"Machine learning allows computers to identify patterns from data."

The wording is different, but the meaning is related.

### 5.8 Text Chunking

Chunking means dividing a large document into smaller sections.

Why is chunking important?

- Large documents are easier to process in smaller sections.
- Relevant information can be retrieved individually.
- Smaller text sections can be supplied to an LLM as context.

Current implementation:

| Setting | Value |
|---|---:|
| Chunk size | 180 words |
| Overlap | 30 words |
| Step size | 150 words |
| Retrieval count | 4 |

### 5.9 Chunk Overlap

Overlap means keeping some words common between consecutive chunks.

Example:

```text
Chunk 1: Words 1 to 180

Chunk 2: Words 151 to 330

Common words: 151 to 180
```

The overlapping words help preserve context between adjacent sections.

### 5.10 Similarity Search

Similarity search compares numerical vectors to find related information.

The current implementation uses:

`faiss.IndexFlatIP`

This performs an exact inner-product search.

Important: Inner product and cosine similarity are not automatically identical. They are equivalent for normalized vectors. The implementation should not be described as cosine similarity unless vector normalization is confirmed.

### 5.11 Top-K Retrieval

Top-K retrieval means selecting the K most relevant results.

In this project:

`TOP_K = 4`

Therefore, up to four relevant document chunks are retrieved for a question.

### 5.12 Context

Context is the additional information supplied to an LLM along with the user's question.

For PDF questions, the retrieved PDF chunks are supplied as context.

For normal General Chat questions, an attached PDF does not automatically become context.

### 5.13 API

API stands for Application Programming Interface.

It allows two software systems to communicate.

Alchie GenX communicates with the Groq service through its API to generate AI responses.

### 5.14 Environment Variables

Environment variables store configuration values separately from application source code.

The Groq API key is stored in the `.env` file and loaded using `python-dotenv`.

This helps prevent API credentials from being hardcoded into Python files.

---

## 6. PDF Processing Implementation

The main PDF processing functions are defined in `app.py`.

### extract_pdf_chunks()

Purpose:
- Reads uploaded PDF files.
- Extracts text page by page using PyPDF.
- Divides text into overlapping chunks.
- Stores file name, category, page number, and content.

Each extracted chunk contains information similar to:

```python
{
    "title": "document.pdf",
    "category": "Uploaded PDF",
    "content": "Extracted document text...",
    "page": 1
}
```

### process_pdfs()

Purpose:
- Calls the PDF extraction function.
- Generates embeddings for extracted chunks.
- Stores the PDF chunks and embeddings in Streamlit session state.

### retrieve_documents()

Purpose:
- Retrieves relevant information.
- Creates a FAISS index.
- Searches using the question embedding.
- Returns up to four matching results.

The function supports:
- PDF-only retrieval.
- Built-in knowledge-only retrieval.
- Combined built-in and PDF retrieval.

### PDF Summarization

The summarization workflow sends extracted PDF content directly to the language model.

Current implementation:
- Supports multiple uploaded PDFs.
- Combines extracted document text.
- Uses a maximum context limit of 50,000 characters.
- If the extracted text exceeds that limit, the middle portion is omitted while the beginning and ending portions are preserved.
- The model is instructed to summarize the supplied content without inventing missing information.

### PDF Question Answering

For explicit PDF questions:
1. The question is identified as PDF-related.
2. PDF chunks are retrieved.
3. Retrieved content is included in the prompt.
4. Groq generates the answer.

The application also instructs the model not to invent PDF content or page references.

---

## 7. AI Modes

### General Chat

Designed for general-purpose conversations.

It can answer everyday questions and provide explanations without automatically using uploaded PDF content.

### Study Mode

Designed for educational assistance.

It uses the built-in knowledge documents for retrieval unless the user explicitly asks about an uploaded PDF.

### Coding Assistant

Designed to assist with programming questions, debugging explanations, and coding-related tasks.

### Writing Assistant

Designed to help users write, rewrite, and improve content.

The selected mode influences the instructions supplied to the LLM.

---

## 8. Chat Management

The application includes:

- New Chat.
- Previous Conversations.
- Clear Current Chat.
- Clear Saved Conversations.
- Helpful response feedback.
- Unhelpful response feedback.

### Chat History Implementation

The application stores messages and saved conversations using Streamlit session state.

Important implementation details:

- Up to 10 saved conversations are retained.
- Previous conversations can be reopened during the current session.
- Up to the last 10 history messages are supplied to response generation.
- Chat data is not stored in a permanent database.

Closing or restarting the application session may result in loss of this session-based data.

---

## 9. Project Structure

```text
Alchie-GenX/
|
|-- app.py
|-- requirements.txt
|-- .gitignore
|
|-- assets/
|
|-- Vectorembedding.ipynb
|-- chatgroqq.py
|-- langchainpromptchaining.py
|-- rag_app.py
|
|-- README.md
|
|-- .env                 # Local secret file; not uploaded
```

### Important Files

| File | Description |
|---|---|
| `app.py` | Main Streamlit application |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Excludes sensitive and unnecessary files |
| `rag_app.py` | Separate RAG-related implementation |
| `chatgroqq.py` | Groq-related experiment or implementation |
| `langchainpromptchaining.py` | Prompt chaining experiment |
| `Vectorembedding.ipynb` | Embedding-related Jupyter notebook |
| `assets/` | Project assets |

The separate Python scripts and notebook are included as project development files. Their integration into the main application should not be assumed unless explicitly imported or called.

---

## 10. Installation and Setup

Follow these steps to run Alchie GenX locally.

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Replace the placeholder with the actual repository URL.

### Step 2: Open the project folder

```bash
cd Alchie-GenX
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 6: Configure the Groq API key

Create a file named `.env` in the project root.

Add:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Replace the placeholder with your actual Groq API key.

Never upload your real API key to GitHub.

### Step 7: Run the application

```bash
python -m streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

---

## 11. Environment Configuration

The application uses:

```python
from dotenv import load_dotenv

load_dotenv(BASE_DIR / ".env")
```

The Groq API key is accessed using:

```python
api_key = os.getenv("GROQ_API_KEY", "").strip()
```

If the key is missing, the application raises a configuration error instead of silently continuing.

---

## 12. Current Limitations

The following capabilities are not currently implemented in the main application:

1. OCR for scanned or image-only PDFs.
2. Permanent database storage.
3. User authentication and account management.
4. Persistent chat history across sessions.
5. Persistent document storage.
6. Voice input and voice output.
7. Live web search integration.
8. Advanced citation verification.
9. Automatic background memory between separate sessions.

Additional limitations:

- PDF extraction depends on selectable text being available.
- Long PDF summaries may omit middle sections when the 50,000-character context limit is exceeded.
- FAISS indexing is created for retrieval during the application's execution.
- Retrieval quality depends on the quality of extracted text and embeddings.
- The saved conversation list is limited to 10 conversations.

---

## 13. Future Development Roadmap

### Phase 1: Testing and Stability
- Test all four AI modes.
- Test general questions with and without PDF uploads.
- Test PDF upload, summary, and follow-up questions.
- Test multiple PDF uploads and removal.
- Improve error handling.
- Verify API configuration and session behavior.

### Phase 2: Advanced Document Intelligence
- OCR support for scanned PDFs.
- Better document chunking.
- Improved retrieval accuracy.
- Better source references and page citations.
- Support for larger documents.

### Phase 3: Advanced AI Features
- Live web search.
- Voice input and output.
- Improved conversational memory.
- More advanced tool integrations.

### Phase 4: Database and Persistence
- User accounts.
- Permanent conversation history.
- Saved documents.
- Persistent user preferences.

### Phase 5: Deployment
- Secure API key management.
- Production deployment.
- Performance optimization.
- Final UI and usability testing.

These are planned improvements, not claims that the features are already available.

---

## 14. Important Python Functions

| Function | Responsibility |
|---|---|
| `load_embedding_model()` | Loads the embedding model |
| `load_static_embeddings()` | Loads embeddings for built-in documents |
| `encode_texts()` | Converts text into vectors |
| `extract_pdf_chunks()` | Extracts and chunks PDF text |
| `process_pdfs()` | Processes uploaded PDFs and creates embeddings |
| `retrieve_documents()` | Retrieves relevant documents using FAISS |
| `get_groq_client()` | Initializes the Groq API client |
| `mode_instructions()` | Returns instructions for the selected mode |
| `is_explicit_pdf_request()` | Identifies explicit PDF-related requests |
| `generate_response()` | Generates AI responses using Groq |
| `render_sources()` | Displays retrieved sources |
| `save_current_chat()` | Saves the current conversation in session state |

---

## 15. Learning Outcomes

Building Alchie GenX provides practical experience with:

- Python application development.
- API integration.
- Prompt Engineering.
- Large Language Models.
- Embeddings and vector representations.
- Semantic Search.
- FAISS vector indexing.
- Retrieval-Augmented Generation.
- PDF processing.
- Text extraction and chunking.
- Streamlit application development.
- Environment variable management.
- AI application architecture.

---

## 16. Important Revision Questions

Use these questions to revise the technical concepts behind the project.

1. What is a Large Language Model?
2. What is Retrieval-Augmented Generation?
3. Why is RAG useful in AI applications?
4. What are embeddings?
5. What is the purpose of Sentence Transformers?
6. What is FAISS?
7. What is semantic search?
8. What is text chunking?
9. Why is chunk overlap required?
10. What is Top-K retrieval?
11. What is the difference between an embedding model and an LLM?
12. What is an API?
13. Why is the Groq API used?
14. What is the purpose of `.env`?
15. How does PDF question answering work in Alchie GenX?
16. What is the difference between retrieval and generation?
17. Why is context supplied to the language model?
18. What is the purpose of Streamlit session state?

---

## 17. Project Status

**Project:** Alchie GenX  
**Category:** Generative AI / AI Assistant / RAG  
**Interface:** Streamlit  
**Language:** Python  
**LLM Provider:** Groq  
**Embedding Model:** all-MiniLM-L6-v2  
**Vector Search:** FAISS  

The application has a working implementation of its main AI assistant and PDF-based RAG workflow. Further testing, improvements, and advanced features remain part of the development roadmap.

---

## 18. Author

**Developed by: Shivam Tiwari**

Alchie GenX is an ongoing learning and development project focused on building practical Generative AI applications.

---

*Alchie GenX â€” Your AI. Your Space. Your Next Move.*
'@ | Set-Content -Path README.md -Encoding utf8


