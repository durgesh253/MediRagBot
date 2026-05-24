from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import shutil
import os
import uvicorn
from app.retriever import load_qa_chain
from app.ingest import ingest_documents
from app.config import DATA_DIR



app = FastAPI()
qa_chain = None

# models
class QueryRequest(BaseModel):
  question: str

class QueryResponse(BaseModel):
  answer: str
  sources: list[str]


# start the app
@app.on_event("startup")
def on_startup():
  global qa_chain
  qa_chain = load_qa_chain()
  ingest_documents(DATA_DIR)

# upload a file
@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    filename = file.filename
    content = await file.read()
    with open(os.path.join(DATA_DIR, filename), "wb") as f:
        f.write(content)
    return {"filename": filename}

# query the model
@app.post("/query", response_model=QueryResponse)
def query_model(request: QueryRequest):
    result = qa_chain({"query": request.question})
    return QueryResponse(answer=result["result"], sources=result["source_documents"])



if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
