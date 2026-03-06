# Graph RAG with Titanic Dataset

A **Graph RAG** system that combines a knowledge graph with vector retrieval to answer questions about the Titanic passenger dataset.

## What is Graph RAG?

- **Vector RAG**: Chunks → Embeddings → Similarity search → LLM
- **Graph RAG**: Add a knowledge graph with entities and relationships. Retrieve by vector **and** expand to graph neighbors for multi-hop context.

## Pipeline

1. **Load data**: Titanic-Dataset.csv (from [Kaggle](https://www.kaggle.com/datasets/yasserh/titanic-dataset))
2. **Build knowledge graph** (NetworkX):
   - Nodes: Passengers with attributes (name, age, sex, class, survived, etc.)
   - Edges: `SAME_TICKET`, `SAME_CABIN` (relationships between passengers)
3. **Create text chunks** from each node (including neighbor context)
4. **Vector store** (ChromaDB) for semantic retrieval
5. **Graph-aware retrieval**: Vector search → expand to graph neighbors
6. **RAG chain**: Retrieved context + LLM (Ollama / Groq)

## Setup

```bash
cd Graph_RAG
pip install -r requirements.txt
```

Place `Titanic-Dataset.csv` in the `Graph_RAG` folder.

## Run

**Notebook:** Open `graph_rag_titanic.ipynb` and execute cells in order.

**Streamlit app:**
```bash
cd Graph_RAG
streamlit run app.py
```
Then click **Load Titanic Data** in the sidebar and start asking questions.

## Example Queries

- "How many passengers survived?"
- "Who traveled in first class?"
- "Which passengers embarked from Southampton?"
- "Who shared a ticket with another passenger?"
