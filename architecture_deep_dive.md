# 🏗️ RAG PDF System - Architecture Deep Dive

## Table of Contents

1. [High-Level Overview](#high-level-overview)
2. [System Components](#system-components)
3. [Data Flow](#data-flow)
4. [Technology Choices Explained](#technology-choices-explained)
5. [Code Walkthrough](#code-walkthrough)
6. [Design Patterns](#design-patterns)
7. [Performance Considerations](#performance-considerations)

---

## High-Level Overview

### What is RAG?

**RAG (Retrieval-Augmented Generation)** is an AI pattern that combines:
- **Retrieval**: Finding relevant information from a knowledge base
- **Augmented**: Adding that information to the prompt
- **Generation**: Using an LLM to generate an answer

**Why RAG?**
- LLMs don't know about your specific documents
- LLMs can hallucinate (make up facts)
- RAG grounds answers in your actual data

**Simple Analogy:**
Think of it like an open-book exam:
1. You read the question (User Query)
2. You search your textbook for relevant sections (Retrieval)
3. You write an answer based on what you found (Generation)

---

## System Components

### Layer 1: API Layer (`app/main.py`)

**Responsibility**: Handle HTTP requests and responses

**Key Components:**

```python
# FastAPI application
app = FastAPI(
    title="RAG PDF System",
    version="1.0.0"
)

# CORS - allows frontend to call API
app.add_middleware(CORSMiddleware, ...)

# Endpoints
@app.post("/upload-pdf")    # Upload and process PDFs
@app.post("/ask")            # Ask questions
@app.get("/health")          # System health check
```

**What happens here:**
1. Receives HTTP requests
2. Validates input data (Pydantic)
3. Calls service layer
4. Formats and returns responses
5. Handles errors

**Example Request Flow:**
```
Client → POST /ask {"question": "What is AI?"} 
       → FastAPI validates with Pydantic
       → Calls qa_service.answer_question()
       → Returns JSON response
```

---

### Layer 2: Service Layer

#### 2.1 PDF Processor Service (`pdf_processor.py`)

**Responsibility**: Convert PDFs into searchable chunks

**Core Algorithm:**

```python
class PDFProcessor:
    def process_pdf(self, file_path):
        # Step 1: Load PDF
        pages = PyPDFLoader(file_path).load()
        # Returns: [Document(page_content="...", metadata={page: 1}), ...]
        
        # Step 2: Split into chunks
        chunks = RecursiveCharacterTextSplitter(
            chunk_size=500,      # ~500 characters per chunk
            chunk_overlap=50     # 50 chars overlap
        ).split_documents(pages)
        
        return chunks, len(pages)
```

**Why Chunk Documents?**

Imagine you have a 100-page book:
- **Without chunking**: You'd send the entire book to the LLM (too large, hits token limits)
- **With chunking**: Split into 500-char sections, retrieve only relevant sections

**Chunking Strategy:**

```
Original Text (2000 characters):
"Artificial intelligence (AI) is the simulation of human 
intelligence processes by machines... [continues]"

↓ RecursiveCharacterTextSplitter ↓

Chunk 1 (0-500 chars):
"Artificial intelligence (AI) is the simulation of human 
intelligence processes by machines, especially computer 
systems. These processes include learning..."
[metadata: {page: 1, chunk_id: 0}]

Chunk 2 (450-950 chars):  ← Note 50 char overlap
"...processes include learning (the acquisition of 
information and rules for using the information), 
reasoning, and self-correction..."
[metadata: {page: 1, chunk_id: 1}]
```

**Why Overlap?**
- Preserves context at chunk boundaries
- Ensures important sentences aren't split awkwardly

**Separator Hierarchy:**
```python
separators=["\n\n", "\n", " ", ""]
```
1. First tries to split on double newline (paragraphs)
2. Then single newline (sentences)
3. Then spaces (words)
4. Finally characters (last resort)

This keeps semantically related text together.

---

#### 2.2 Vector Store Service (`vector_store.py`)

**Responsibility**: Store and search document embeddings

**What is an Embedding?**

An embedding converts text into a vector of numbers that captures meaning:

```
Text: "The cat sat on the mat"
         ↓ Embedding Model ↓
Vector: [0.23, -0.45, 0.67, 0.12, ..., 0.89]
        384 numbers (dimensions)

Similar texts = similar vectors:
"The cat sat on the mat"    → [0.23, -0.45, 0.67, ...]
"A feline rested on a rug"  → [0.21, -0.43, 0.69, ...]
                                  ↑ Close in vector space
```

**How FAISS Works:**

```
┌─────────────────────────────────────────────┐
│           FAISS Vector Index                │
│                                             │
│  Vector 1: [0.2, -0.4, ...]  → Document 1  │
│  Vector 2: [0.5, 0.3, ...]   → Document 2  │
│  Vector 3: [0.1, -0.2, ...]  → Document 3  │
│  ...                                        │
│  Vector N: [0.3, 0.1, ...]   → Document N  │
│                                             │
│  Optimized for fast similarity search       │
└─────────────────────────────────────────────┘

Query: "What is AI?"
  ↓ Convert to vector: [0.22, -0.41, ...]
  ↓ FAISS searches for nearest neighbors
  ↓ Returns: Documents 1, 3, 7 (most similar)
```

**Key Operations:**

```python
class VectorStoreService:
    def add_documents(self, documents):
        # 1. Convert text to embeddings
        embeddings = self.embeddings.embed_documents([d.page_content for d in documents])
        # embeddings = [[0.23, ...], [0.45, ...], ...]
        
        # 2. Add to FAISS index
        self.vector_store.add_documents(documents)
        
        # 3. Persist to disk
        self.vector_store.save_local("./faiss_db")
    
    def similarity_search(self, query, k=3):
        # 1. Convert query to embedding
        query_embedding = self.embeddings.embed_query(query)
        # [0.21, -0.43, ...]
        
        # 2. Find k nearest neighbors
        results = self.vector_store.similarity_search_with_score(query, k=k)
        # [(Document, similarity_score), ...]
        
        return results
```

**Similarity Calculation:**

Uses **cosine similarity** - measures the angle between vectors:

```
Vector A: [0.5, 0.5]       Vector A
    ↘                         ╱
     ↘ θ (small angle)       ╱
      ↘                    ╱ 
       Vector B: [0.6, 0.4]

Cosine Similarity = cos(θ)
- If θ = 0°   → similarity = 1.0 (identical)
- If θ = 45°  → similarity = 0.7 (similar)
- If θ = 90°  → similarity = 0.0 (unrelated)
```

**Why FAISS?**
- Fast: Can search millions of vectors in milliseconds
- Efficient: Uses optimized C++ underneath
- Local: No API calls, runs on your machine

---

#### 2.3 QA Service (`qa_service.py`)

**Responsibility**: Answer questions using RAG

**The RAG Pipeline (LCEL Chain):**

```python
rag_chain = (
    {
        "context": retriever | format_docs, 
        "question": RunnablePassthrough()
    }
    | prompt_template
    | llm
    | StrOutputParser()
)
```

**Breaking it down:**

**Step 1: Retrieval**
```python
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
# This creates a retriever that fetches top 3 similar documents

context = retriever | format_docs
# retriever fetches documents
# | (pipe) passes them to format_docs
# format_docs formats them into a string
```

**Step 2: Format Context**
```python
def format_docs(docs):
    formatted = []
    for i, doc in enumerate(docs, 1):
        formatted.append(f"""
[Source {i} - {doc.metadata['filename']}, Page {doc.metadata['page']}]:
{doc.page_content}
        """)
    return "\n\n".join(formatted)

# Result:
"""
[Source 1 - ml_book.pdf, Page 5]:
Machine learning is a subset of AI that enables systems to learn...

[Source 2 - ml_book.pdf, Page 12]:
Deep learning uses neural networks with multiple layers...

[Source 3 - ml_book.pdf, Page 20]:
Common applications include image recognition and NLP...
"""
```

**Step 3: Prompt Template**
```python
prompt_template = PromptTemplate(
    template="""
You are a helpful AI assistant.

Use the following context to answer the question.

Context:
{context}

Question: {question}

Detailed Answer:
    """
)

# After filling:
"""
You are a helpful AI assistant.

Use the following context to answer the question.

Context:
[Source 1 - ml_book.pdf, Page 5]:
Machine learning is a subset of AI that enables systems to learn...
...

Question: What is machine learning?

Detailed Answer:
"""
```

**Step 4: LLM Generation**
```python
llm = Ollama(model="llama3.2", temperature=0.1)
# temperature=0.1 → more deterministic, less creative
# temperature=0.9 → more creative, less consistent

response = llm.invoke(filled_prompt)
# LLM reads the context and question
# Generates answer based on provided information
```

**Step 5: Parse Output**
```python
parser = StrOutputParser()
# Simply extracts the string response from LLM output
```

**Complete Flow Example:**

```
Input: "What is machine learning?"

↓ Step 1: Retrieval
Retrieved 3 chunks about ML from vector store

↓ Step 2: Format
Context = "[Source 1]...\n[Source 2]...\n[Source 3]..."

↓ Step 3: Fill Prompt
Full prompt with context and question

↓ Step 4: LLM
Ollama generates: "Based on the provided context, machine 
learning is a subset of artificial intelligence that..."

↓ Step 5: Parse
Extract string answer

↓ Output:
{
  "answer": "Based on the provided context...",
  "sources": [...],
  "context_used": true
}
```

---

### Layer 3: Models Layer (`models/schemas.py`)

**Responsibility**: Data validation and serialization

**Pydantic Models:**

```python
class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)

# This automatically:
# 1. Validates question is not empty
# 2. Validates top_k is between 1-10
# 3. Provides default value for top_k
# 4. Generates JSON schema for API docs
```

**Validation Example:**

```python
# Valid ✅
request = QuestionRequest(question="What is AI?", top_k=5)

# Invalid ❌ - will raise validation error
request = QuestionRequest(question="", top_k=15)
# Error: question must have min_length=1
# Error: top_k must be <= 10
```

**Why Pydantic?**
- Auto-validates incoming data
- Auto-generates API documentation
- Converts between Python objects and JSON
- Type safety with IDE autocomplete

---

### Layer 4: Configuration (`config.py`)

**Responsibility**: Centralized configuration management

```python
class Settings(BaseSettings):
    ollama_model: str = "llama3.2"
    chunk_size: int = 500
    
    class Config:
        env_file = ".env"

@lru_cache()
def get_settings():
    return Settings()
```

**How it works:**

1. Reads from `.env` file
2. Falls back to default values if not in `.env`
3. `@lru_cache()` ensures single instance (singleton pattern)
4. Type-safe with IDE autocomplete

**Environment Variable Priority:**
```
.env file > Environment Variables > Default Values
```

---

## Data Flow

### Flow 1: PDF Upload

```
┌─────────────┐
│   Client    │
└──────┬──────┘
       │ POST /upload-pdf
       │ (PDF file in multipart/form-data)
       ▼
┌──────────────────────────────────────┐
│  FastAPI Endpoint                    │
│  • Validates PDF file                │
│  • Saves to uploads/ temporarily     │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  PDF Processor Service               │
│  Step 1: Load PDF                    │
│    • PyPDFLoader.load()              │
│    • Extract text from pages         │
│    Result: [Document, Document, ...] │
│                                      │
│  Step 2: Split into chunks           │
│    • RecursiveCharacterTextSplitter  │
│    • chunk_size=500, overlap=50      │
│    Result: 45 chunks                 │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  Vector Store Service                │
│  Step 1: Generate embeddings         │
│    Input: ["chunk 1 text", ...]      │
│    Model: all-MiniLM-L6-v2          │
│    Output: [[0.2, ...], [0.5, ...]]  │
│                                      │
│  Step 2: Add to FAISS index          │
│    • Store vectors                   │
│    • Store metadata                  │
│                                      │
│  Step 3: Persist to disk             │
│    • ./faiss_db/faiss_index.faiss   │
│    • ./faiss_db/faiss_index.pkl     │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  Response to Client                  │
│  {                                   │
│    "filename": "doc.pdf",            │
│    "num_pages": 10,                  │
│    "num_chunks": 45,                 │
│    "status": "success"               │
│  }                                   │
└──────────────────────────────────────┘
```

---

### Flow 2: Question Answering

```
┌─────────────┐
│   Client    │
└──────┬──────┘
       │ POST /ask
       │ {"question": "What is AI?", "top_k": 3}
       ▼
┌──────────────────────────────────────┐
│  FastAPI Endpoint                    │
│  • Validates request                 │
│  • Calls qa_service                  │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  QA Service - Step 1: Retrieval      │
│                                      │
│  Vector Store searches:              │
│    Query: "What is AI?"              │
│      ↓                               │
│    Embedding: [0.22, -0.41, ...]     │
│      ↓                               │
│    FAISS similarity search           │
│      ↓                               │
│    Top 3 chunks:                     │
│    1. "AI is the simulation..."      │
│       (score: 0.89)                  │
│    2. "Machine learning is..."       │
│       (score: 0.85)                  │
│    3. "Deep learning uses..."        │
│       (score: 0.82)                  │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  QA Service - Step 2: Context Build  │
│                                      │
│  Format retrieved chunks:            │
│  """                                 │
│  [Source 1 - ai_book.pdf, Page 2]:  │
│  AI is the simulation...             │
│                                      │
│  [Source 2 - ai_book.pdf, Page 5]:  │
│  Machine learning is...              │
│                                      │
│  [Source 3 - ai_book.pdf, Page 8]:  │
│  Deep learning uses...               │
│  """                                 │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  QA Service - Step 3: Prompt         │
│                                      │
│  Fill template:                      │
│  "You are a helpful assistant...     │
│                                      │
│  Context:                            │
│  [Source 1 - ai_book.pdf, Page 2]:  │
│  AI is the simulation...             │
│  ...                                 │
│                                      │
│  Question: What is AI?               │
│                                      │
│  Detailed Answer:"                   │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  Ollama LLM                          │
│                                      │
│  Receives filled prompt              │
│  Generates answer based on context   │
│  Returns:                            │
│  "Based on the provided context,     │
│   artificial intelligence (AI) is    │
│   the simulation of human            │
│   intelligence processes by          │
│   machines, including learning,      │
│   reasoning, and self-correction..." │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  QA Service - Step 4: Format         │
│                                      │
│  Build response object:              │
│  {                                   │
│    "question": "What is AI?",        │
│    "answer": "Based on...",          │
│    "sources": [                      │
│      {                               │
│        "content": "AI is...",        │
│        "page": 2,                    │
│        "filename": "ai_book.pdf",    │
│        "score": 0.89                 │
│      },                              │
│      ...                             │
│    ],                                │
│    "context_used": true              │
│  }                                   │
└──────┬───────────────────────────────┘
       │
       ▼
┌──────────────────────────────────────┐
│  Response to Client                  │
│  (JSON with answer and sources)      │
└──────────────────────────────────────┘
```

---

## Technology Choices Explained

### Why FastAPI?
- **Fast**: Built on Starlette and Pydantic (very fast)
- **Async**: Native async/await support
- **Auto Docs**: Generates OpenAPI/Swagger docs automatically
- **Type Safety**: Uses Python type hints
- **Easy**: Simple, intuitive API

### Why LangChain?
- **Abstractions**: Pre-built components for RAG
- **Flexibility**: Supports multiple LLMs and vector stores
- **LCEL**: Chain components together elegantly
- **Community**: Large ecosystem of integrations

### Why FAISS?
- **Speed**: Extremely fast similarity search
- **Local**: No API calls, complete privacy
- **Scalable**: Handles millions of vectors
- **Free**: Open source, no costs

### Why Ollama?
- **Local**: Runs on your machine (privacy)
- **Free**: No API costs
- **Easy**: Simple installation and model management
- **Flexible**: Supports many open-source models

### Why Sentence Transformers?
- **Quality**: State-of-the-art embeddings
- **Efficient**: Small models (MiniLM = 80MB)
- **Pretrained**: No training needed
- **Specialized**: Models for different use cases

---

## Design Patterns Used

### 1. **Service Layer Pattern**
Separates business logic from API layer:
```
API Layer (main.py) → Service Layer → Data Layer
```

### 2. **Dependency Injection**
```python
# Services are created once
pdf_processor = PDFProcessor()
vector_store = VectorStoreService()
qa_service = QAService(vector_store)  # Injected

# Used across all requests
@app.post("/ask")
async def ask_question(request: QuestionRequest):
    return qa_service.answer_question(...)  # Reuse
```

### 3. **Singleton Pattern**
```python
@lru_cache()
def get_settings():
    return Settings()

# get_settings() always returns same instance
```

### 4. **Chain of Responsibility (LCEL)**
```python
rag_chain = step1 | step2 | step3 | step4
# Each step processes and passes to next
```

### 5. **Repository Pattern**
```python
class VectorStoreService:
    def add_documents(...)
    def similarity_search(...)
    def get_collection_stats(...)
    # Abstracts storage implementation
```

---

## Performance Considerations

### 1. **Embedding Model Size**
```
all-MiniLM-L6-v2:
  - Size: 80MB
  - Dimensions: 384
  - Speed: Fast
  - Accuracy: Good

paraphrase-multilingual-mpnet-base-v2:
  - Size: 420MB
  - Dimensions: 768
  - Speed: Slower
  - Accuracy: Better
```

Choose based on your needs.

### 2. **Chunk Size Trade-offs**

```
Small chunks (200-300 chars):
  ✅ More precise retrieval
  ✅ Better for specific facts
  ❌ May lose context
  ❌ More chunks to store

Large chunks (1000-1500 chars):
  ✅ More context preserved
  ✅ Fewer chunks to store
  ❌ Less precise retrieval
  ❌ May exceed LLM context limits
```

### 3. **Number of Retrieved Chunks (top_k)**

```
top_k = 1:
  ✅ Fastest
  ❌ May miss relevant info

top_k = 3:
  ✅ Good balance
  ✅ Sufficient context

top_k = 10:
  ✅ Comprehensive
  ❌ Slower
  ❌ May include irrelevant chunks
```

### 4. **LLM Model Selection**

```
llama3.2:1b
  - Size: 1.3GB
  - Speed: Very fast
  - Quality: Basic

llama3.2:3b
  - Size: 2GB
  - Speed: Fast
  - Quality: Good

llama3.2:8b
  - Size: 4.7GB
  - Speed: Moderate
  - Quality: Very good

llama3.3:70b
  - Size: 40GB
  - Speed: Slow
  - Quality: Excellent
```

---

This architecture provides a solid foundation for building a production RAG system. It's modular, scalable, and easy to extend with additional features!
