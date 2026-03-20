"""
RAG Demo App Backend (FastAPI)
- /upload: Upload a document (txt, md, pdf)
- /ask: Ask a question (RAG pipeline)
- /reset: Clear vector store
"""
import os
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import base64
from pydantic import BaseModel
from fastapi import Body, Header
import openai
try:
    # New OpenAI client (v1+)
    from openai import OpenAI as OpenAIClient
    _HAS_NEW_OPENAI_CLIENT = True
except Exception:
    OpenAIClient = None
    _HAS_NEW_OPENAI_CLIENT = False
try:
    from sentence_transformers import SentenceTransformer
    import faiss
    _HAS_FAISS = True
except Exception:
    SentenceTransformer = None
    faiss = None
    _HAS_FAISS = False
import tempfile
import math
import hashlib

# Config
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Initialize FastAPI
app = FastAPI(title="RAG Demo App")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def ensure_cors_headers(request, call_next):
    # Ensure basic CORS headers are present even when an error occurs
    try:
        response = await call_next(request)
    except Exception as exc:
        # If an exception bubbles up, return a JSON error with CORS headers
        import traceback
        tb = traceback.format_exc()
        resp = JSONResponse(status_code=500, content={"error": "internal server error", "trace": tb})
        resp.headers.setdefault("Access-Control-Allow-Origin", "*")
        resp.headers.setdefault("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        resp.headers.setdefault("Access-Control-Allow-Headers", "*")
        return resp
    response.headers.setdefault("Access-Control-Allow-Origin", "*")
    response.headers.setdefault("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
    response.headers.setdefault("Access-Control-Allow-Headers", "*")
    return response

# In-memory vector store
class VectorStore:
    def __init__(self):
        self.text_chunks: List[str] = []
        self.embeddings = None
        self.index = None
        if _HAS_FAISS:
            self.model = SentenceTransformer(EMBED_MODEL)
        else:
            self.model = None

    def add_chunks(self, chunks: List[str]):
        self.text_chunks = chunks
        if _HAS_FAISS:
            self.embeddings = self.model.encode(chunks, show_progress_bar=False)
            self.index = faiss.IndexFlatL2(self.embeddings.shape[1])
            self.index.add(self.embeddings)
        else:
            # Use OpenAI embeddings as a fallback (requires OPENAI_API_KEY)
            if not OPENAI_API_KEY:
                # Fall back to deterministic local embeddings when no key is provided
                self.embeddings = [self._deterministic_embedding(c) for c in chunks]
                return
            try:
                if _HAS_NEW_OPENAI_CLIENT:
                    client = OpenAIClient(api_key=OPENAI_API_KEY)
                    resp = client.embeddings.create(model="text-embedding-3-small", input=chunks)
                    # resp.data[*].embedding
                    self.embeddings = [d.embedding for d in resp.data]
                else:
                    openai.api_key = OPENAI_API_KEY
                    resp = openai.Embedding.create(model="text-embedding-3-small", input=chunks)
                    self.embeddings = [item['embedding'] for item in resp['data']]
            except Exception as e:
                # If OpenAI fails (quota, network, etc.), fall back to deterministic local embeddings
                self.embeddings = [self._deterministic_embedding(c) for c in chunks]

    def _cosine(self, a, b):
        # compute cosine similarity
        dot = 0.0
        na = 0.0
        nb = 0.0
        for x, y in zip(a, b):
            dot += x * y
            na += x * x
            nb += y * y
        if na == 0 or nb == 0:
            return 0.0
        return dot / (math.sqrt(na) * math.sqrt(nb))

    def search(self, query: str, top_k: int = 4):
        if _HAS_FAISS:
            q_emb = self.model.encode([query])
            D, I = self.index.search(q_emb, top_k)
            return [(self.text_chunks[i], float(D[0][j])) for j, i in enumerate(I[0])]
        else:
            if not self.embeddings:
                return []
            # Try using OpenAI for the query embedding, but fall back to deterministic local embedding
            try:
                if _HAS_NEW_OPENAI_CLIENT and OPENAI_API_KEY:
                    client = OpenAIClient(api_key=OPENAI_API_KEY)
                    q_resp = client.embeddings.create(model="text-embedding-3-small", input=[query])
                    q_emb = q_resp.data[0].embedding
                elif OPENAI_API_KEY:
                    openai.api_key = OPENAI_API_KEY
                    q_resp = openai.Embedding.create(model="text-embedding-3-small", input=[query])
                    q_emb = q_resp['data'][0]['embedding']
                else:
                    q_emb = self._deterministic_embedding(query)
            except Exception:
                q_emb = self._deterministic_embedding(query)
            sims = []
            for idx, emb in enumerate(self.embeddings):
                score = self._cosine(q_emb, emb)
                sims.append((idx, score))
            sims.sort(key=lambda x: x[1], reverse=True)
            results = []
            for i, s in sims[:top_k]:
                results.append((self.text_chunks[i], float(s)))
            return results

    def reset(self):
        self.text_chunks = []
        self.embeddings = None
        self.index = None

    def _deterministic_embedding(self, text: str, dim: int = 64):
        # Create a deterministic embedding from text using SHA256 digest
        h = hashlib.sha256(text.encode('utf-8')).digest()
        # Expand or repeat digest to fill requested dim (bytes -> floats in [0,1])
        vals = []
        i = 0
        while len(vals) < dim:
            b = h[i % len(h)]
            vals.append((b / 255.0) * 2 - 1)  # map 0..255 to -1..1
            i += 1
        return vals

vector_store = VectorStore()

# Helper: Chunk text
def chunk_text(text: str, chunk_size: int = 500) -> List[str]:
    lines = text.splitlines()
    chunks = []
    chunk = []
    total = 0
    for line in lines:
        if total + len(line) > chunk_size and chunk:
            chunks.append(" ".join(chunk))
            chunk = []
            total = 0
        chunk.append(line)
        total += len(line)
    if chunk:
        chunks.append(" ".join(chunk))
    return chunks

# Upload endpoint
@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    try:
        ext = file.filename.split(".")[-1].lower()
        content = await file.read()
        if ext in ["txt", "md"]:
            text = content.decode("utf-8", errors="ignore")
        elif ext == "pdf":
            try:
                import PyPDF2
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(content)
                    tmp.flush()
                    reader = PyPDF2.PdfReader(tmp.name)
                    text = "\n".join(page.extract_text() or "" for page in reader.pages)
            except Exception as e:
                return JSONResponse(status_code=400, content={"error": f"PDF parse error: {e}"})
        else:
            return JSONResponse(status_code=400, content={"error": "Unsupported file type"})
        chunks = chunk_text(text)
        vector_store.add_chunks(chunks)
        return {"chunks": len(chunks)}
    except Exception as exc:
        # Log traceback to file for debugging and return JSON error (with CORS headers via middleware)
        import traceback
        tb = traceback.format_exc()
        try:
            with open('upload_error.log','a', encoding='utf-8') as f:
                f.write(tb + '\n---\n')
        except Exception:
            pass
        return JSONResponse(status_code=500, content={"error": "upload failed", "detail": str(exc)})

# Ask endpoint
class AskRequest(BaseModel):
    question: str
    top_k: Optional[int] = 4

@app.post("/ask")
async def ask(req: AskRequest):
    if not (vector_store.index or vector_store.embeddings):
        return JSONResponse(status_code=400, content={"error": "No document uploaded"})
    retrieved = vector_store.search(req.question, top_k=req.top_k)
    context = "\n---\n".join([c[0] for c in retrieved])
    # Use OpenAI LLM for answer synthesis
    if not OPENAI_API_KEY:
        return JSONResponse(status_code=400, content={"error": "OpenAI API key not set"})
    prompt = f"""Answer the question using only the context below. Cite relevant text.\n\nContext:\n{context}\n\nQuestion: {req.question}\nAnswer:"""
    if _HAS_NEW_OPENAI_CLIENT:
        client = OpenAIClient(api_key=OPENAI_API_KEY)
        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=256,
                temperature=0.2,
            )
            answer = response.choices[0].message.content.strip()
        except Exception:
            # Try the newer Responses API surface
            try:
                resp = client.responses.create(model="gpt-3.5-turbo", input=prompt)
                # Responses API may return output as list of content objects
                if hasattr(resp, 'output'):
                    # join text pieces
                    parts = []
                    for item in resp.output:
                        if isinstance(item, dict) and 'content' in item:
                            for c in item['content']:
                                if c.get('type') == 'output_text':
                                    parts.append(c.get('text',''))
                    answer = "".join(parts).strip()
                else:
                    answer = str(resp)
            except Exception:
                answer = ""
    else:
        openai.api_key = OPENAI_API_KEY
        try:
            # Old openai package
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=256,
                temperature=0.2,
            )
            answer = response.choices[0].message.content.strip()
        except Exception:
            try:
                # Some versions used openai.ChatCompletion.create with different attribute
                response = openai.ChatCompletion.create(model="gpt-3.5-turbo", messages=[{"role": "user", "content": prompt}])
                answer = response.choices[0].message.content.strip()
            except Exception:
                answer = ""
    # If LLM returned nothing, fall back to showing the top retrieved chunk so UI displays something
    if not answer or not str(answer).strip():
        try:
            if retrieved and len(retrieved) > 0:
                answer = (retrieved[0][0][:400] + ("..." if len(retrieved[0][0]) > 400 else ""))
            else:
                answer = "No answer generated."
            with open('upload_error.log','a', encoding='utf-8') as f:
                f.write('LLM returned empty; falling back to top chunk\n')
        except Exception:
            answer = "No answer generated."

    return {"answer": answer, "sources": [c[0] for c in retrieved]}

# Reset endpoint
@app.post("/reset")
async def reset():
    vector_store.reset()
    return {"status": "reset"}


class ScreenshotPayload(BaseModel):
    filename: str
    data_base64: str


@app.post('/save_screenshot')
async def save_screenshot(payload: ScreenshotPayload):
    try:
        # sanitize filename
        fname = os.path.basename(payload.filename)
        out_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'screenshots')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, fname)
        with open(out_path, 'wb') as f:
            f.write(base64.b64decode(payload.data_base64))
        return {"saved": out_path}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.post("/upload_raw")
async def upload_raw(content: bytes = Body(...), filename: Optional[str] = Header(None)):
    # Simple raw upload endpoint for debugging multipart issues
    try:
        return {"len": len(content), "filename": filename}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
