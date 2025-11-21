# LangChain RAG Chatbot - Modular Version

Complete RAG chatbot implementation using LangChain framework, split into modular files for easy understanding and customization.

## 📋 File Structure

```
langchain_1_data_loader.py      # Load & convert recipes to LangChain Documents
langchain_2_text_splitter.py    # Split documents into chunks
langchain_3_vector_store.py     # Create embeddings and vector store
langchain_4_retriever.py        # Advanced retrieval methods
langchain_5_chatbot.py          # Complete interactive chatbot
requirements_langchain.txt      # LangChain dependencies
```

## 🚀 Quick Start

### 1. Installation

```bash
# Install LangChain and dependencies
pip install langchain langchain-community sentence-transformers chromadb
```

### 2. Run the Pipeline

Execute each script in order:

```bash
# Step 1: Load and convert data to LangChain Documents
python langchain_1_data_loader.py

# Step 2: Split documents into chunks
python langchain_2_text_splitter.py

# Step 3: Create vector store with embeddings
python langchain_3_vector_store.py

# Step 4: Test retrieval methods (optional)
python langchain_4_retriever.py

# Step 5: Run the chatbot!
python langchain_5_chatbot.py
```

## 📝 Detailed Module Descriptions

### 1. Data Loader (`langchain_1_data_loader.py`)

**Purpose:** Load recipes and convert to LangChain Documents

**Key Features:**
- Loads from processed recipes JSON
- Converts to LangChain `Document` objects
- Automatically handles metadata
- Creates structured content

**Usage:**
```python
from langchain_1_data_loader import LangChainRecipeLoader

loader = LangChainRecipeLoader()
documents = loader.load_from_processed_file()

print(f"Loaded {len(documents)} documents")
```

**Output:** List of LangChain Documents ready for splitting

---

### 2. Text Splitter (`langchain_2_text_splitter.py`)

**Purpose:** Split documents into optimal-sized chunks

**Key Features:**
- Uses `RecursiveCharacterTextSplitter`
- Configurable chunk size and overlap
- Preserves metadata automatically
- Smart splitting at natural boundaries

**Usage:**
```python
from langchain_2_text_splitter import LangChainRecipeSplitter

splitter = LangChainRecipeSplitter()
chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")
```

**Output:** List of chunked Documents

---

### 3. Vector Store (`langchain_3_vector_store.py`)

**Purpose:** Create embeddings and vector database

**Key Features:**
- Uses HuggingFace embeddings
- ChromaDB for vector storage
- Automatic persistence
- Built-in testing

**Usage:**
```python
from langchain_3_vector_store import LangChainVectorStore

vs_manager = LangChainVectorStore()
vectorstore = vs_manager.create_from_documents(chunks)

# Test search
results = vs_manager.test_similarity_search("pancakes", k=3)
```

**Output:** Persistent ChromaDB vector store

---

### 4. Retriever (`langchain_4_retriever.py`)

**Purpose:** Advanced retrieval methods

**Key Features:**
- Basic similarity search
- Retrieval with scores
- Metadata filtering
- Maximum Marginal Relevance (MMR) for diverse results
- Multi-query retrieval

**Usage:**
```python
from langchain_4_retriever import LangChainRetriever

retriever = LangChainRetriever()

# Basic retrieval
results = retriever.basic_retrieve("breakfast recipes", k=5)

# With scores
results_with_scores = retriever.retrieve_with_scores("desserts", k=5)

# MMR for diverse results
diverse_results = retriever.mmr_retrieve("chicken", k=5)
```

**Retrieval Methods:**
- `basic_retrieve()` - Standard similarity search
- `retrieve_with_scores()` - With relevance scores
- `retrieve_by_metadata()` - Filter by category, cuisine, etc.
- `mmr_retrieve()` - Maximum Marginal Relevance (diverse results)

---

### 5. Chatbot (`langchain_5_chatbot.py`)

**Purpose:** Complete interactive RAG chatbot

**Key Features:**
- `RetrievalQA` chain integration
- Conversation memory support
- Custom prompts
- Source attribution
- Interactive chat interface

**Usage:**
```python
from langchain_5_chatbot import LangChainFoodChatbot

# Initialize
chatbot = LangChainFoodChatbot(use_openai=False, use_memory=True)

# Chat
response = chatbot.chat("How do I make pancakes?")
print(response['answer'])
print(response['sources'])
```

**Interactive Mode:**
```bash
python langchain_5_chatbot.py
```

**Commands:**
- `exit` - Quit chatbot
- `clear` - Clear conversation memory
- `stats` - Show statistics
- `search <query>` - Direct similarity search

---

## 🆚 LangChain vs Manual Implementation

### Code Comparison

**Manual Version:**
```python
# ~500 lines total across 7 files
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(texts)
collection.add(ids=ids, embeddings=embeddings)
results = collection.query(query_embeddings=[embedding])
response = generate_response(results)
```

**LangChain Version:**
```python
# ~300 lines total across 5 files
embeddings = HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2')
vectorstore = Chroma.from_documents(docs, embeddings)
qa_chain = RetrievalQA.from_chain_type(llm, retriever=vectorstore.as_retriever())
response = qa_chain({"query": "How to make pancakes?"})
```

### Feature Comparison

| Feature | Manual | LangChain |
|---------|--------|-----------|
| **Code Length** | ~500 lines | ~300 lines |
| **Setup Time** | More steps | Faster |
| **Learning Curve** | Deep understanding | Quick results |
| **Customization** | Full control | Some limitations |
| **Built-in Features** | Build yourself | Chains, memory, agents |
| **Dependencies** | 10 packages | 20+ packages |
| **Performance** | Optimized | Some overhead |
| **Debugging** | Easier to trace | More abstraction |

---

## 🎯 LangChain Advantages

### 1. **Built-in Chains**
```python
# RetrievalQA - Question answering
# ConversationalRetrievalChain - With memory
# RefineChain - Multi-step refinement
```

### 2. **Conversation Memory**
```python
memory = ConversationBufferMemory()
# Automatically tracks conversation history
```

### 3. **Multiple Retrieval Methods**
```python
# MMR - Maximum Marginal Relevance
# Multi-query - Generate multiple queries
# Contextual compression - Compress retrieved docs
```

### 4. **Easy LLM Switching**
```python
# Switch between LLMs easily
llm = OpenAI()           # OpenAI
llm = HuggingFaceHub()   # HuggingFace
llm = Anthropic()        # Claude
```

### 5. **Document Loaders**
```python
# Built-in loaders for many formats
JSONLoader, PDFLoader, CSVLoader, etc.
```

---

## 🔧 Customization

### Change Embedding Model

In any file:
```python
embeddings = HuggingFaceEmbeddings(
    model_name='all-mpnet-base-v2'  # Better quality
    # or 'multi-qa-mpnet-base-dot-v1'  # Optimized for Q&A
)
```

### Adjust Chunk Size

In `langchain_2_text_splitter.py`:
```python
splitter = LangChainRecipeSplitter(
    chunk_size=1024,    # Larger chunks
    chunk_overlap=100   # More overlap
)
```

### Enable OpenAI

In `langchain_5_chatbot.py`:
```python
chatbot = LangChainFoodChatbot(
    use_openai=True,
    api_key='your-api-key-here'
)
```

### Add Metadata Filtering

```python
# Filter by category
results = retriever.retrieve_by_metadata(
    "dessert recipes",
    filter_dict={'category': 'desserts'},
    k=5
)
```

---

## 📊 Example Queries

The chatbot can handle:

- **Recipe searches:** "Show me vegetarian pasta recipes"
- **Cooking questions:** "How long to bake chicken?"
- **Ingredient-based:** "What to make with eggs?"
- **Dietary:** "Gluten-free desserts"
- **Techniques:** "How to caramelize onions?"

---

## 🐛 Troubleshooting

**Issue:** "Collection not found"
- **Solution:** Run `langchain_3_vector_store.py` first

**Issue:** Want to rebuild vector store
```bash
# Delete old store
rm -rf food_vector_db/langchain

# Rebuild
python langchain_3_vector_store.py
```

**Issue:** Out of memory during embedding
- **Solution:** Reduce chunk size or process in batches

---

## 🎓 When to Use LangChain

**Use LangChain When:**
- ✅ Need to prototype quickly
- ✅ Building complex chains (multi-step reasoning)
- ✅ Want conversation memory
- ✅ Need to switch between LLMs
- ✅ Using multiple tools/integrations

**Use Manual When:**
- ✅ Learning RAG fundamentals
- ✅ Need maximum performance
- ✅ Want full control
- ✅ Simple, focused use case

---

## 📈 Next Steps

1. **Add More Data:** Scrape more recipes or use recipe APIs
2. **Better LLM:** Use OpenAI GPT-4 or Claude
3. **Add Agents:** Use LangChain agents for complex tasks
4. **Web Interface:** Add Streamlit or Gradio UI
5. **Deploy:** Deploy with FastAPI + Docker

---

## 📚 Resources

- [LangChain Docs](https://python.langchain.com/)
- [ChromaDB Docs](https://docs.trychroma.com/)
- [Sentence Transformers](https://www.sbert.net/)

---

**Happy Cooking with LangChain! 🍳🔗**