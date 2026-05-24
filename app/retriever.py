# load FAISS → embed query → search → LLM answer

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
# FIX: Explicitly target the retrieval sub-module path
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import PromptTemplate
from app.config import *

# Modern LangChain retrieval chains expect '{input}', not '{question}'
MEDICAL_PROMPT = PromptTemplate(
  template="""You are a medical document assistant.
  Use ONLY the context below to answer the question.
  If the answer is not in the context, say "I don't know".

  Context: {context}

  Question: {input}

  Answer:""",
  input_variables=["context", "input"]
)

def load_qa_chain():
  # Load FAISS index from disk
  embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
  vectorstore = FAISS.load_local(
    FAISS_INDEX_PATH,
    embeddings,
    allow_dangerous_deserialization=True
  )
  retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

  # Build modern retrieval chain components
  llm = ChatOpenAI(model=LLM_MODEL, temperature=0)
  
  # This helper chain binds your LLM and custom prompt structure
  combine_docs_chain = create_stuff_documents_chain(
    llm=llm,
    prompt=MEDICAL_PROMPT
  )
  
  # Final chain assembly 
  chain = create_retrieval_chain(
    retriever=retriever,
    combine_docs_chain=combine_docs_chain
  )
  
  return chain
