# src/api.py
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, Dict, Any

from src.telemetry_loader import telemetry_loader
from agent.langgraph_agent import run_langgraph_agent  # LangGraph decision engine

app = FastAPI(
    title="AERIS Ground Control Station (GCS) API",
    description="Backend API streaming telemetry, degradation state, and LangGraph SOP maintenance advice.",
    version="1.0.0"
)

# Enable CORS for React Vite Frontend (http://localhost:5173)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class AgentEvaluationRequest(BaseModel):
    frame_index: int = 0
    override_query: Optional[str] = None

@app.get("/api/telemetry/frame")
async def get_telemetry_frame(index: int = Query(0, ge=0)):
    """Fetch structured telemetry and Person 1 degradation/RUL data by frame index."""
    try:
        frame_data = telemetry_loader.get_frame_by_index(index)
        return {"status": "success", "data": frame_data}
    except IndexError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching telemetry: {str(e)}")

@app.post("/api/agent/evaluate")
async def evaluate_agent(request: AgentEvaluationRequest):
    """
    Evaluates telemetry frame through Person 1 metrics -> Structured Evidence -> LangGraph Agent -> LLM Judge
    """
    try:
        # Fetch exact frame data
        telemetry_frame = telemetry_loader.get_frame_by_index(request.frame_index)
        
        # Execute LangGraph decision loop with structured evidence
        agent_result = run_langgraph_agent(
            telemetry_data=telemetry_frame,
            custom_query=request.override_query
        )
        
        return {
            "status": "success",
            "frame_index": request.frame_index,
            "telemetry_summary": telemetry_frame,
            "agent_evaluation": agent_result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent evaluation failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.py:app", host="127.0.0.1", port=8000, reload=True)