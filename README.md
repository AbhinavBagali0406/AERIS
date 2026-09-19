<div align="center">

# AERIS

### Aero Engine Reliability & Integrity System

**AI-Enabled Real-Time Digital Twin & Telemetry System for MALE UAV Piston Engines**

</div>


>    **An Independent R&D Engineering Initiative**  
>    **Target Platform:** Ground Control Station (GCS) Cockpit & Airbase Workflows.
>    **Project Developers:** Abhijna Nairy & Abhinav Bagali

---

## 📌 Project Overview
**AERIS** (*Aero Engine Reliability & Integrity System*) is an indigenous, full-stack, software-based Digital Twin and agentic decision-support platform engineered for Medium-Altitude Long-Endurance (MALE) UAV aero piston engines. 

Current aero piston engine monitoring systems in MALE UAVs are reactive, static, and isolated—flagging issues only after physical component failure has begun. AERIS addresses this core operational deficit by coupling **physics-guided Exhaust Gas Temperature (EGT) Digital Twin regression** with **data-driven XGBoost anomaly detection**[cite: 1, 2]. The platform evaluates live thermal stress, projects Remaining Useful Life (RUL) trajectories, and delivers airworthiness-verified maintenance actions.

AERIS features a **Self-Correcting LangGraph Decision Engine** governed by an **LLM Safety Judge**. This architecture audits all generated ground crew advisories against official Lycoming manuals and military SOPs in real time, preventing hallucinated sensor metrics or ungrounded maintenance steps.

---



## 📐 System Architecture & Pipeline Logic

## Technology Stack

* **Core Engine & Agent System:** Python 3.11+, LangChain, LangGraph, FastAPI (Uvicorn), Groq API (`llama-3.1-8b-instant`), Pydantic[cite: 1].
* **Vector Store & Embeddings:** ChromaDB (Persistent Store), `BAAI/bge-small-en-v1.5` HuggingFace Embeddings[cite: 1].
* **Frontend Cockpit UI:** React 18, Vite, Tailwind CSS (v4), Recharts, Axios, Lucide Icons[cite: 1].
* **Machine Learning & Analytics:** XGBoost Digital Twin (EGT Regression & Anomaly Probability), PyTorch, PyArrow (Parquet Storage)[cite: 1, 2, 3].

---

## 📂 Project Directory Workspace

```plaintext
aeris/
├── .env                                            # API Keys & Environment Configuration
├── .gitignore                                      # Production Git exclusions (Raw CSVs, Models, Caches)
├── README.md                                       # System Architecture & Documentation
├── requirements.txt                                # Python Dependencies
├── xgboost_aero_piston_model.pkl                   # Trained XGBoost Anomaly Checkpoint[cite: 1]
│
├── agent/                                          # Agentic AI & RAG Decision Engine
│   ├── build_rag_vectorstore.py                    # Vector DB Ingestion & ChromaDB Persistence[cite: 1]
│   ├── langgraph_agent.py                          # LangGraph Decision Graph & LLM Safety Judge[cite: 1]
│   ├── rag_chain.py                                # RAG Chain Retrieval Wrapper[cite: 1]
│   └── test_rag_retrieval.py                       # Vector DB Search Test Harness[cite: 1]
│
├── data/                                           # Telemetry Datasets & Outputs
│   ├── outputs/                                    # Standardized Output CSVs[cite: 1, 2]
│   ├── processed/                                  # High-Performance Parquet Data Files[cite: 1]
│   └── raw/                                        # Raw Flight Logs & Parameter Files[cite: 1]
│
├── gcs_dashboard/                                  # React + Vite + Tailwind Cockpit UI
│   ├── src/
│   │   ├── App.jsx                                 # Interactive GCS Cockpit UI Component[cite: 1]
│   │   ├── index.css                               # Dark Theme Styles & Tailwind Directives[cite: 1]
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js                              # Vite Plugin Configuration[cite: 1]
│
├── RAGKnowlegdeBase/                               # Lycoming Manuals & Airworthiness Directives[cite: 1]
├── src/                                            # Ingestion Pipelines & Backend Bridge
│   ├── api.py                                      # FastAPI Endpoint Server[cite: 1]
│   ├── convert_to_parquet.py                       # Parquet Dataset Converter
│   ├── ngafid_adapter.py                           # Telemetry Adapter & Standardization Scripts[cite: 1, 2]
│   └── telemetry_loader.py                         # Windowed Frame Query Utility
└── vectorstore/                                    # Persistent ChromaDB Vector Storage[cite: 1]
```

⚙️ Installation & Local Deployment
### Prerequisites

   1. Python 3.11+.
   2. Node.js (v18+) and npm
   3. Groq API Key
```
# Clone the repository
   git clone [https://github.com/AbhinavBagali0406/AERIS.git](https://github.com/AbhinavBagali0406/AERIS.git)
   cd AERIS

# Create and activate virtual environment
   python -m venv venv

# On Windows PowerShell:
   venv\Scripts\activate

# On Linux/macOS:
   source venv/bin/activate

# Install Python requirements
   pip install -r requirements.txt

```
---
2. Configure Environment Variables
   Create a .env file in the root workspace directory:
   ```GROQ_API_KEY=your_groq_api_key_here```
   
4. Process Telemetry Dataset
   Convert raw flight logs to high-performance Parquet format:
   ```src/convert_to_parquet.py```
   
6. Launch FastAPI Server
   Start the backend server:
   ```src.api:app --reload --port 8000```
   
8. API Swagger Documentation:
   ```http://127.0.0.1:8000/docs```
   
10. Launch React GCS Cockpit Dashboard
   In a separate terminal window:
   ```
   cd gcs_dashboard
   npm install
   npm run dev
   ```
## 🛡️ LLM Safety Judge & Airworthiness Compliance
To meet airworthiness standards, generative AI outputs must be validated before presentation to operators. AERIS uses a two-stage guardrail system:
  1. **Deterministic Rule Overrides**  Critical thermal excursions or low-RUL flags bypass LLM generation and directly trigger mandatory airworthiness directives.  
  2. **Pydantic LLM Safety Judge**: Non-critical generated advisories are evaluated against retrieved technical manuals. If the Safety Judge detects ungrounded claims or hallucinated metrics, it rejects the draft and passes detailed feedback back to the generator node for correction.

## 📊 Datasets & Technical Disclaimers
  1. **CAFUC2 Benchmark Dataset** — A general-aviation proxy benchmark dataset used to evaluate Digital Twin EGT behaviour under throttle-surge scenarios.
  2. **NGAFID Dataset** — A flight-telemetry dataset used for XGBoost-based anomaly probability scoring.
  3. _**Disclaimer** — AERIS is an independent research prototype designed to demonstrate the feasibility of the proposed methodology for UAV engine health monitoring._

## 📜 Authors & Acknowledgments
  1. **Lead Developers**: Abhijna Nairy & Abhinav Bagali
  2. **Institutional Context**: Computer Science & Engineering, RNS Institute of Technology
