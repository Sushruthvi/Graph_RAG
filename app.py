"""
Graph RAG with Titanic - Streamlit App
Chat with the Titanic passenger dataset using Graph RAG (knowledge graph + vector retrieval).
"""

import os
from pathlib import Path

import pandas as pd
import networkx as nx
import streamlit as st
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama

st.set_page_config(page_title="Graph RAG - Titanic", page_icon="🚢", layout="centered")

st.markdown("""
<style>
    .stChatMessage { padding: 1rem; }
    div[data-testid="stSidebar"] { background: linear-gradient(180deg, #0f4c5c 0%, #1b2838 100%); }
    .main-header { font-size: 1.8rem; font-weight: 600; color: #0f4c5c; margin-bottom: 0.5rem; }
    .sub-header { color: #6b7280; font-size: 0.95rem; margin-bottom: 1.5rem; }
</style>
""", unsafe_allow_html=True)


def get_llm():
    """Groq → Ollama → HuggingFace fallback."""
    api_key = os.environ.get("GROQ_API_KEY") or st.session_state.get("groq_key", "")
    if api_key:
        try:
            llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0, api_key=api_key)
            llm.invoke("Hi")
            return llm, "Groq (llama-3.1-8b)"
        except Exception:
            pass
    try:
        llm = ChatOllama(model="llama3.2", temperature=0)
        llm.invoke("Hi")
        return llm, "Ollama (llama3.2)"
    except Exception:
        try:
            from langchain_community.llms import HuggingFacePipeline
            from transformers import pipeline
            pipe = pipeline("text-generation", model="gpt2", max_new_tokens=200)
            llm = HuggingFacePipeline(pipeline=pipe)
            return llm, "HuggingFace (gpt2)"
        except Exception:
            return None, "No LLM available"


def build_graph_rag(csv_path: Path, persist_dir: str = "./chroma_titanic_db"):
    """Load Titanic CSV, build graph, create vector store, return RAG chain."""
    df = pd.read_csv(csv_path)
    EMBARKED_MAP = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}

    def get_embarked_name(x):
        if pd.isna(x) or str(x).strip() == "":
            return "Unknown"
        return EMBARKED_MAP.get(str(x).strip(), str(x))

    df["EmbarkedName"] = df["Embarked"].apply(get_embarked_name)

    G = nx.Graph()
    for _, row in df.iterrows():
        pid = int(row["PassengerId"])
        age = row["Age"] if pd.notna(row["Age"]) else "unknown"
        cabin = str(row["Cabin"]) if pd.notna(row["Cabin"]) and str(row["Cabin"]).strip() else "None"
        fare = row["Fare"] if pd.notna(row["Fare"]) else 0
        G.add_node(
            pid,
            name=row["Name"],
            age=age,
            sex=row["Sex"],
            pclass=int(row["Pclass"]),
            survived=int(row["Survived"]),
            fare=fare,
            cabin=cabin,
            embarked=row["EmbarkedName"],
            ticket=str(row["Ticket"]) if pd.notna(row["Ticket"]) else "",
            sibsp=int(row["SibSp"]),
            parch=int(row["Parch"]),
        )

    ticket_groups = df.groupby("Ticket")
    for ticket, grp in ticket_groups:
        if pd.isna(ticket) or len(grp) < 2:
            continue
        pids = grp["PassengerId"].tolist()
        for i, a in enumerate(pids):
            for b in pids[i + 1:]:
                G.add_edge(int(a), int(b), relation="SAME_TICKET")

    cabin_df = df[df["Cabin"].notna() & (df["Cabin"].astype(str).str.strip() != "")]
    for cabin, grp in cabin_df.groupby("Cabin"):
        if len(grp) < 2:
            continue
        pids = grp["PassengerId"].tolist()
        for i, a in enumerate(pids):
            for b in pids[i + 1:]:
                if not G.has_edge(a, b):
                    G.add_edge(int(a), int(b), relation="SAME_CABIN")

    def node_to_text(nid, include_neighbors=True, graph=None):
        data = G.nodes[nid]
        age = data["age"] if data["age"] != "unknown" else "unknown age"
        survival = "survived" if data["survived"] == 1 else "did not survive"
        cabin = data["cabin"] if data["cabin"] != "None" else "no cabin"
        text = (
            f"Passenger {data['name']} (ID {nid}): {age} years old, {data['sex']}. "
            f"Traveled in class {data['pclass']} from {data['embarked']}. "
            f"Fare: {data['fare']}. Cabin: {cabin}. {survival.capitalize()}."
        )
        if include_neighbors and graph and nid in graph:
            neighbors = list(graph.neighbors(nid))
            if neighbors:
                rels = []
                for v in neighbors[:5]:
                    edge_data = graph.get_edge_data(nid, v) or {}
                    rel = edge_data.get("relation", "related")
                    vname = graph.nodes[v].get("name", v)
                    rels.append(f"{rel} {vname}")
                text += " Related: " + "; ".join(rels)
        return text

    documents = []
    n_total = len(df)
    n_survived = df["Survived"].sum()
    n_pclass1, n_pclass2, n_pclass3 = (df["Pclass"] == 1).sum(), (df["Pclass"] == 2).sum(), (df["Pclass"] == 3).sum()
    summary_text = (
        f"Titanic dataset summary: {n_total} passengers total. "
        f"{int(n_survived)} survived, {int(n_total - n_survived)} did not survive. "
        f"Class distribution: {n_pclass1} in 1st class, {n_pclass2} in 2nd class, {n_pclass3} in 3rd class. "
        f"Ports: Southampton (S), Cherbourg (C), Queenstown (Q)."
    )
    documents.append(Document(page_content=summary_text, metadata={"passenger_id": -1, "source": "summary"}))

    for nid in G.nodes():
        text = node_to_text(nid, include_neighbors=True, graph=G)
        documents.append(Document(page_content=text, metadata={"passenger_id": nid, "source": "titanic"}))

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
    )
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_dir,
    )
    pid_to_doc = {d.metadata["passenger_id"]: d for d in documents}

    def graph_rag_retrieve(query, k=6, expand_neighbors=2):
        base_docs = vectorstore.similarity_search(query, k=k)
        seen_ids = set()
        result_docs = []
        for doc in base_docs:
            pid = doc.metadata.get("passenger_id")
            if pid is not None and pid not in seen_ids:
                seen_ids.add(pid)
                result_docs.append(doc)
            if pid is not None and pid in G and expand_neighbors > 0:
                for neighbor_id in list(G.neighbors(pid))[:expand_neighbors]:
                    if neighbor_id not in seen_ids and neighbor_id in pid_to_doc:
                        seen_ids.add(neighbor_id)
                        result_docs.append(pid_to_doc[neighbor_id])
        return result_docs[: k + k * expand_neighbors]

    llm, llm_name = get_llm()
    if llm is None:
        raise RuntimeError("No LLM available. Install Ollama or set GROQ_API_KEY.")

    prompt = PromptTemplate.from_template("""You must answer ONLY using the information in the context below about the Titanic dataset. Do NOT use external knowledge.

Context (passenger records and relationships):
{context}

Question: {input}

Answer based only on the context. If the answer is not in the context, say 'I don't have enough information.'""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    def get_context(query):
        docs = graph_rag_retrieve(query, k=6, expand_neighbors=2)
        return format_docs(docs)

    def prepare_input(q):
        q = q if isinstance(q, str) else q.get("input", "")
        return {"context": get_context(q), "input": q}

    rag_chain = RunnableLambda(prepare_input) | prompt | llm | StrOutputParser()
    return rag_chain, len(documents), G.number_of_nodes(), G.number_of_edges(), llm_name


def main():
    st.title("🚢 Graph RAG - Titanic")
    st.caption("Ask questions about the Titanic passenger dataset. Uses knowledge graph + vector retrieval.")

    with st.sidebar:
        st.header("⚙️ Setup")
        groq_key = st.text_input(
            "Groq API Key (optional)",
            type="password",
            placeholder="gsk_...",
            help="Leave empty to use Ollama locally.",
        )
        if groq_key:
            st.session_state["groq_key"] = groq_key

        csv_path = Path(__file__).parent / "Titanic-Dataset.csv"
        if not csv_path.exists():
            csv_path = Path("Titanic-Dataset.csv")

        if st.button("Load Titanic Data", type="primary"):
            if not csv_path.exists():
                st.error("Titanic-Dataset.csv not found. Place it in the Graph_RAG folder.")
            else:
                with st.spinner("Building graph, embedding, indexing..."):
                    try:
                        rag_chain, num_chunks, n_nodes, n_edges, llm_name = build_graph_rag(csv_path)
                        st.session_state["rag_chain"] = rag_chain
                        st.session_state["ready"] = True
                        st.session_state["llm_name"] = llm_name
                        st.session_state["graph_stats"] = (n_nodes, n_edges)
                        st.success(f"Ready! {num_chunks} chunks, {n_nodes} nodes, {n_edges} edges. LLM: {llm_name}")
                    except Exception as e:
                        st.error(str(e))

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    if "ready" not in st.session_state:
        st.info("👈 Click **Load Titanic Data** in the sidebar to start.")
        return

    if "graph_stats" in st.session_state:
        n_nodes, n_edges = st.session_state["graph_stats"]
        st.caption(f"Graph: {n_nodes} passengers, {n_edges} relationships | LLM: {st.session_state.get('llm_name', '?')}")

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Ask about Titanic passengers..."):
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    answer = st.session_state["rag_chain"].invoke(prompt)
                    st.markdown(answer)
                    st.session_state["messages"].append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(str(e))


if __name__ == "__main__":
    main()
