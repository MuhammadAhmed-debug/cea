# CEP AI Agentic RAG — Starter Implementation

This is the implementation starter for the CEP baseline document  
**CEP_AI_Agentic_RAG_Undergraduate** (IE-473 Artificial Intelligence, Undergraduate).

## Project
**Autonomous Multi-Agent Clinical & Regulatory Triage Assistant with Verifiable Hybrid RAG**

## Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your corpus documents to data/corpus/ (40-60 files: PDF, DOCX, HTML, MD)

# 4. Run the CLI
python src/main.py --query "What is the max dosage of Drug X for renally-impaired patients?" --corpus data/corpus
```

## Project Structure

```
src/main.py              # CLI entry point + agentic control loop
src/config.py            # Settings (models, thresholds, latency budgets)
src/ingestion/           # Layout-aware parser + table-aware chunker
src/retrieval/           # Dense, sparse, hybrid (RRF), cross-encoder reranker
src/agents/              # LangGraph state machine: planner, router, grader, synthesizer
src/assurance/           # Citation verifier, temporal resolver, JSON trace logger
src/evaluation/          # Golden dataset loader + metrics (Recall@5, MRR, nDCG)
```

## Diagrams

View the Mermaid flow diagrams in `diagrams/`:
- `system_architecture.mmd` — Figure 1 (four assurance layers)
- `agentic_control_graph.mmd` — Figure 2 (LangGraph + bounded reflection loop)
- `hybrid_retrieval_pipeline.mmd` — Figure 3 (hybrid retrieval)
- `temporal_conflict_resolution.mmd` — bonus
- `citation_verification_flow.mmd` — bonus
- `end_to_end_query_flow.mmd` — bonus

Open any `.mmd` file at [mermaid.live](https://mermaid.live) or in VS Code with the Mermaid extension.

## Evaluation Targets (from CEP baseline)

| Metric | Target |
|--------|--------|
| Recall@5 | ≥ 0.85 |
| Faithfulness (RAGAS/NLI) | ≥ 0.92 |
| Answer correctness vs Naive Baseline | ≥ +20% |
| P95 latency (multi-hop) | < 12.0 s |
| P95 latency (single-hop) | < 4.0 s |
| Abstention accuracy (unanswerable) | ≥ 90% |

## Milestones (2 Weeks)

- **Week 1:** Corpus curation & ingestion + hybrid retrieval + naive RAG baseline
- **Week 2:** Agentic control graph + guardrails + ablation study + report + demo

## Docker

```bash
docker build -t cep-rag .
docker run --rm cep-rag python src/main.py --query "your question"
```

## Alignment with Rubric (100 marks)

- Hybrid Ingestion & Retrieval Engineering — 20%
- Agentic Architecture & Control Flow — 30%
- Temporal Reasoning & Hallucination Guardrails — 20%
- Empirical Evaluation & Ablation Analysis — 20%
- Code Quality, Traceability & Defense — 10%
