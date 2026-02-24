import os
import tempfile
import streamlit as st
import chromadb
from chromadb.config import Settings

from ingest import read_file_text, prepare_chunks_for_doc, embed_texts
from rag import embed_query, answer_with_rag
from audit import init_audit_db, log_query, read_recent_logs

DB_DIR = "data/chroma_db"
COLLECTION_NAME = "secure_docs"
DOCS_DIR = "docs"


def get_collection():
    os.makedirs(DB_DIR, exist_ok=True)
    client = chromadb.PersistentClient(path=DB_DIR, settings=Settings(anonymized_telemetry=False))
    return client.get_or_create_collection(name=COLLECTION_NAME)

def main():
    st.set_page_config(page_title="Secure RAG MVP", layout="wide")
    st.title("🔒 Secure Enterprise Doc Assistant (MVP Demo)")

    init_audit_db()
    col = get_collection()

    # 角色模拟（MVP 用下拉代替 SSO）
    st.sidebar.header("👤 User Context (MVP)")
    role = st.sidebar.selectbox("Select role", ["employee", "finance", "hr", "admin"])

    st.sidebar.markdown("---")
    st.sidebar.header("📄 Upload & Ingest")
    uploaded = st.sidebar.file_uploader("Upload file (PDF/DOCX/TXT/MD)", type=["pdf", "docx", "txt", "md"])

    # 给上传文档设置权限（RBAC）
    access_roles = st.sidebar.multiselect(
        "Access roles for this document",
        ["employee", "finance", "hr", "admin"],
        default=["employee", "admin"]
    )

    if st.sidebar.button("Ingest all docs folder"):
        for filename in os.listdir(DOCS_DIR):
            file_path = os.path.join(DOCS_DIR, filename)
            raw_text = read_file_text(file_path)

            # 根据文件名自动设权限（demo用）
            if "employee" in filename:
                roles = ["employee", "admin"]
            elif "finance" in filename:
                roles = ["finance", "admin"]
            elif "salary" in filename:
                roles = ["hr", "admin"]
            else:
                roles = ["admin"]

            chunks, metadatas, ids = prepare_chunks_for_doc(filename, raw_text, roles)
            embeddings = embed_texts(chunks)

            col.upsert(
                ids=ids,
                documents=chunks,
                embeddings=embeddings,
                metadatas=metadatas
            )

        st.sidebar.success("All docs ingested.")

    if uploaded and st.sidebar.button("Ingest to Vector DB"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded.name}") as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = tmp.name

        try:
            raw_text = read_file_text(tmp_path)
            doc_name = uploaded.name
            chunks, metadatas, ids = prepare_chunks_for_doc(doc_name, raw_text, access_roles)
            embeddings = embed_texts(chunks)

            col.upsert(
                ids=ids,
                documents=chunks,
                embeddings=embeddings,
                metadatas=metadatas
            )
            st.sidebar.success(f"Ingested: {doc_name} (chunks={len(chunks)})")
        except Exception as e:
            st.sidebar.error(f"Ingest failed: {e}")
        finally:
            os.remove(tmp_path)

    st.markdown("### 💬 Ask a question")
    question = st.text_input("Question (natural language)")

    top_k = st.slider("Top-K retrieval", 2, 10, 5)

    if st.button("Run Query") and question.strip():
        q_emb = embed_query(question)

        # ✅ 关键：retrieval 阶段权限过滤
        # Chroma 支持 where filter，但对 list 字段过滤能力有限。
        # MVP 解决方案：先扩大 top_k 检索，再在应用层按 access_roles 过滤。
        # （企业版会用更强的过滤/索引设计或支持 array-contains 的向量库）
        raw = col.query(
            query_embeddings=[q_emb],
            n_results=top_k * 4,  # 扩大候选集
            include=["documents", "metadatas", "distances", "ids"]
        )

        docs = raw["documents"][0]
        metas = raw["metadatas"][0]

        allowed_contexts = []
        retrieved_doc_names = []

        for d, m in zip(docs, metas):
            if role in (m.get("access_roles") or []):
                allowed_contexts.append({
                    "text": d,
                    "doc_name": m.get("doc_name", "unknown"),
                    "chunk_id": m.get("chunk_id", -1)
                })
                retrieved_doc_names.append(m.get("doc_name", "unknown"))
            if len(allowed_contexts) >= top_k:
                break

        if not allowed_contexts:
            st.warning("❌ No authorized context found for your role. (retrieval filtered)")
            log_query(role, question, [])
            return

        answer = answer_with_rag(question, allowed_contexts)

        st.markdown("### ✅ Answer")
        st.write(answer)

        st.markdown("### 📌 Retrieved Sources (authorized)")
        for i, c in enumerate(allowed_contexts, start=1):
            st.markdown(f"**Source {i}:** `{c['doc_name']}` chunk `{c['chunk_id']}`")
            st.caption(c["text"][:400] + ("..." if len(c["text"]) > 400 else ""))

        # 审计日志
        unique_docs = sorted(list(set(retrieved_doc_names)))
        log_query(role, question, unique_docs)

    st.markdown("---")
    st.markdown("### 🧾 Audit Logs (latest 20)")
    logs = read_recent_logs(limit=20)
    for ts, user_role, q, retrieved_docs in logs:
        st.markdown(f"- **{ts}** | role=`{user_role}` | q=`{q}` | docs=`{retrieved_docs}`")

if __name__ == "__main__":
    main()

