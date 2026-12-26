# SIRI Replication

Replication of **"Toward Top-Down Reasoning: An Explainable Multi-Agent Approach for Visual Question Answering"** (SIRI, IEEE TMM 2026) as a final-year project.

## Architecture Overview
- **Responder (VLM):** Produces top-2 answers with output-probability-based confidence and an image caption.
- **Seeker (LLM):** Identifies relevant issue, generates hypotheses, computes confidence score and confidence word, and maintains a knowledge base.
- **Integrator:** Re-asks the VLM per hypothesis and performs weighted voting.

## Setup
1. Activate the existing virtual environment in PowerShell:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
