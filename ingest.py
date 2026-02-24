import os
from typing import List, Dict, Tuple
from pypdf import PdfReader
import docx
import tiktoken
from openai import OpenAI

client = OpenAI()

def read_file_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        reader = PdfReader(file_path)
        return "\n".join([(p.extract_text() or "") for p in reader.pages])
    elif ext == ".docx":
        d = docx.Document(file_path)
        return "\n".join([p.text for p in d.paragraphs])
    elif ext in [".txt", ".md"]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def chunk_text(text: str, max_tokens: int = 350, overlap: int = 60) -> List[str]:
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)
    chunks = []
    i = 0
    while i < len(tokens):
        window = tokens[i:i+max_tokens]
        chunks.append(enc.decode(window))
        i += max_tokens - overlap
    return [c.strip() for c in chunks if c.strip()]

def embed_texts(texts: List[str], model: str = "text-embedding-3-small") -> List[List[float]]:
    # 批量embedding
    resp = client.embeddings.create(model=model, input=texts)
    return [d.embedding for d in resp.data]

def prepare_chunks_for_doc(doc_name: str, raw_text: str, access_roles: List[str]) -> Tuple[List[str], List[Dict]]:
    chunks = chunk_text(raw_text)
    metadatas = []
    ids = []
    for idx, ch in enumerate(chunks):
        ids.append(f"{doc_name}::chunk_{idx}")
        metadatas.append({
            "doc_name": doc_name,
            "chunk_id": idx,
            "access_roles": access_roles  # 关键：权限写入metadata
        })
    return chunks, metadatas, ids
