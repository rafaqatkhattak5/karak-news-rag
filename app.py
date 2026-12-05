import os
import pandas as pd
import chromadb
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
from google.genai import types

BASE = os.path.dirname(os.path.abspath(__file__))
API_KEY = os.environ["GEMINI_API_KEY"]
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBED_MODEL = "gemini-embedding-001"

client = genai.Client(api_key=API_KEY)

df = pd.read_csv(os.path.join(BASE, "karak_news_full.csv"))
df["text"] = df["headline"] + ". " + df["body"]

chroma = chromadb.Client()
collection = chroma.get_or_create_collection(
    name="karak_news", metadata={"hnsw:space": "cosine"}
)
if collection.count() == 0:
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=df["text"].tolist(),
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )
    collection.add(
        ids=[str(i) for i in df["id"]],
        documents=df["text"].tolist(),
        embeddings=[e.values for e in result.embeddings],
        metadatas=[{"date": d, "category": c} for d, c in zip(df["date"], df["category"])],
    )


def rag_answer(question, n_results=5):
    q = client.models.embed_content(
        model=EMBED_MODEL,
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    res = collection.query(query_embeddings=[q.embeddings[0].values], n_results=n_results)
    docs, metas = res["documents"][0], res["metadatas"][0]

    context = "\n\n".join(f"[{m['date']} | {m['category']}] {d}" for d, m in zip(docs, metas))
    prompt = f"""You are a friendly news assistant for Karak.
Answer the question using ONLY the news below.
Keep the answer short and clear. Mention the date of the news.
Reply in the same language as the question.
If the answer is not in the news, say exactly: "I don't have news about this."

NEWS:
{context}

QUESTION: {question}

ANSWER:"""
    response = client.models.generate_content(model=MODEL, contents=prompt)
    answer = response.text.strip()

    sources = []
    if "don't have news" not in answer.lower():
        sources = [
            {"headline": d.split(". ")[0], "date": m["date"], "category": m["category"]}
            for d, m in list(zip(docs, metas))[:3]
        ]
    return {"answer": answer, "sources": sources}


app = FastAPI(title="Karak News AI")


class Question(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
def home():
    with open(os.path.join(BASE, "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/ask")
def ask(body: Question):
    try:
        return rag_answer(body.question)
    except Exception as e:
        print("Error:", e)
        return {"answer": "Sorry, the AI is busy right now. Please try again in a moment.", "sources": []}
