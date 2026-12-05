# Karak News AI (RAG Chatbot)

A RAG (Retrieval-Augmented Generation) chatbot that answers questions about local Karak news.

![Karak News AI chat](IMG_1234.jpg)

## How it works
1. News (headline + body) is converted to embeddings with Gemini (`gemini-embedding-001`)
2. Embeddings are stored in ChromaDB
3. A question is embedded and the closest news items are retrieved
4. Gemini answers using only the retrieved news, and the UI shows the sources

## Tech
Python, FastAPI, ChromaDB, Gemini API, HTML/CSS/JS (glass UI)

## Run
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
uvicorn app:app --reload
