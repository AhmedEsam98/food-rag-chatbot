# api.py
import logging
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from typing import List, Optional
import uvicorn

# Import your existing classes
from rag_core.chatbot import LangChainFoodChatbot
import config

# Configure Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ProductionAPI")

app = FastAPI(title="Food RAG API", version="1.0.0")

# --- Global Instance Management ---
# We load the chatbot ONCE during startup, not per request
chatbot_instance: Optional[LangChainFoodChatbot] = None

@app.on_event("startup")
async def startup_event():
    global chatbot_instance
    logger.info("Initializing Chatbot System...")
    # Use existing logic from chatbot.py
    chatbot_instance = LangChainFoodChatbot(
        use_openai=False, # Set to True for production quality
        use_memory=True
    )
    logger.info("Chatbot System Ready.")

# --- Pydantic Models for Data Validation ---
class ChatRequest(BaseModel):
    query: str
    session_id: Optional[str] = "default"

class Source(BaseModel):
    title: str
    category: str
    preview: str

class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    processing_time: float = 0.0

# --- Endpoints ---

@app.get("/health")
async def health_check():
    """Health check for Kubernetes/AWS load balancers"""
    if chatbot_instance:
        return {"status": "healthy", "vector_store": "connected"}
    raise HTTPException(status_code=503, detail="System initializing")

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    """Production chat endpoint"""
    if not chatbot_instance:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Use the existing chat method from chatbot.py
        response = chatbot_instance.chat(request.query)
        
        return ChatResponse(
            answer=response['answer'],
            sources=[
                Source(
                    title=s['title'], 
                    category=s['category'], 
                    preview=s['preview']
                ) for s in response['sources']
            ]
        )
    except Exception as e:
        logger.error(f"Error processing request: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal processing error")

if __name__ == "__main__":
    # In production, you usually run this via Gunicorn/Uvicorn command line
    uvicorn.run(app, host="0.0.0.0", port=8000)