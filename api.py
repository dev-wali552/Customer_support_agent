from contextlib import asynccontextmanager
__import__('pysqlite3')   #chromodb uses sqlite but render linux servers operate on an older version of sqlite which wont work so pysqlite-3 is used so that chromadb can use that instead of the old sqlite
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')  #tricking chromadb to use pysqlite3 instead of sqlite3 by renaming it
from fastapi import FastAPI
from pydantic import BaseModel
from ingest import build_vectorstore
from graph import build_graph
from dotenv import load_dotenv
load_dotenv()
from fastapi.middleware.cors import CORSMiddleware

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ---- everything before yield = startup ----
    vectorstore = build_vectorstore()
    app.state.graph = build_graph(vectorstore)
    yield
    # ---- everything after yield = shutdown (cleanup, if you ever need it) ----
    # nothing to clean up right now, so this stays empty

app = FastAPI(lifespan=lifespan)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://chipper-meerkat-6938c5.netlify.app"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    thread_id: str = "default"

@app.post("/chat")
async def chat(req: ChatRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    result = await app.state.graph.ainvoke(
        {"messages": [("user", req.message)]},
        config=config
    )
    return {"response": result["messages"][-1].content, "action": result.get("action")}