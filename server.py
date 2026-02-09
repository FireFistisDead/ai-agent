from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from rag_agent import get_agent_executor
import uvicorn
import os

app = FastAPI()

# Initialize agent
agent_executor = None

@app.on_event("startup")
async def startup_event():
    global agent_executor
    try:
        agent_executor = get_agent_executor()
        print("Agent initialized successfully.")
    except Exception as e:
        print(f"Failed to initialize agent: {e}")

class QueryRequest(BaseModel):
    # ElevenLabs might send more data, but we only care about 'question' as per n8n setup
    question: str

@app.post("/webhook")
async def webhook(request: QueryRequest):
    global agent_executor
    if not agent_executor:
        # Try to initialize again if valid credentials weren't present at startup but are now
        try:
            agent_executor = get_agent_executor()
        except Exception:
            raise HTTPException(status_code=500, detail="Agent not initialized. Check server logs/env variables.")
    
    try:
        print(f"Received question: {request.question}")
        response = agent_executor.invoke({"input": request.question})
        output = response.get("output", "Sorry, I couldn't generate a response.")
        print(f"Generated response: {output}")
        return {"response": output}
    except Exception as e:
        print(f"Error processing request: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
