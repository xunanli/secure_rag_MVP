from typing import List, Dict, Tuple
from openai import OpenAI

client = OpenAI()

SYSTEM_PROMPT = """你是企业内部文档助手。必须严格基于提供的上下文回答。
如果上下文不包含答案，直接说“我在你有权限访问的资料中找不到答案”。不要编造。"""

def build_prompt(question: str, contexts: List[Dict]) -> str:
    # contexts: [{"text":..., "doc_name":..., "chunk_id":...}, ...]
    ctx_block = ""
    for i, c in enumerate(contexts, start=1):
        ctx_block += f"\n[Source {i}] doc={c['doc_name']} chunk={c['chunk_id']}\n{c['text']}\n"

    return f"""{SYSTEM_PROMPT}

用户问题：{question}

可用上下文（仅限授权内容）：
{ctx_block}

请用中文回答，并在最后列出引用来源 Source 编号。"""

def answer_with_rag(question: str, retrieved: List[Dict], model: str = "gpt-4o-mini") -> str:
    prompt = build_prompt(question, retrieved)
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    return resp.choices[0].message.content

def embed_query(query: str, model: str = "text-embedding-3-small") -> List[float]:
    resp = client.embeddings.create(model=model, input=query)
    return resp.data[0].embedding