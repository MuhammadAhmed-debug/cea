# CEP Solution — Autonomous Multi-Agent Clinical & Regulatory Triage Assistant with Verifiable Hybrid RAG

**Course:** IE-473 Artificial Intelligence (Undergraduate)  
**Academic Level:** Undergraduate (Semester 7) | **Group Size:** 2-3 students  
**Duration:** 2 Weeks | **Mapped:** CLO-3 | PLO-3 (Design)  
**Problem Domain:** Autonomous Agents & Hybrid RAG  

---

## 1. Executive Summary

This solution implements an **Agentic RAG system** for healthcare compliance officers and clinical pharmacists who must cross-reference dense, multi-modal documentation (clinical trial PDFs, drug-interaction tables, hospital SOPs, regulatory advisories) before approving treatment protocols or drug-formulary updates.

A standard RAG pipeline fails here because:
- Naive dense vector search misses exact drug codes, dosage thresholds, and tabular contraindications
- Conflicting policies across publication dates cause outdated/hallucinated synthesis
- A single LLM call cannot decompose multi-hop queries or self-correct on insufficient evidence

**Our solution:** A four-layer agentic system with:
1. **Knowledge Layer** — structure-aware ingestion with temporal metadata
2. **Retrieval Layer** — hybrid dense (vector) + sparse (BM25) with RRF fusion + cross-encoder reranking
3. **Agentic Control Layer** — LangGraph state machine: Planner → Tool Router → Grader → Synthesizer/Verifier, with bounded self-reflection (max 3 iterations)
4. **Assurance Layer** — claim-level citation verification, temporal conflict resolution, abstention guardrail

---

## 2. Problem Statement (Restated)

> **Design, implement, and empirically evaluate an Agentic RAG system capable of autonomous query decomposition, hybrid retrieval (dense semantic + sparse lexical/tabular), iterative self-reflection (grading retrieved evidence and reformulating queries upon low confidence), temporal conflict resolution, and strict claim-level citation verification under strict latency and compute budgets.**

**Real-world scenario:** Healthcare compliance officers and hospital clinical pharmacists cross-reference dense, multi-modal documentation before approving treatment protocols or drug-formulary updates.

---

## 3. System Architecture (Figure 1 — Four Assurance Layers)

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER QUERY                                  │
│  "Can we prescribe Drug X to a renally-impaired patient per latest SOP?"│
└─────────────────────┬───────────────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│  LAYER 1 — KNOWLEDGE (Corpus Construction)                          │
│  • 40-60 authentic docs (guidelines, FDA advisories, PK tables, SOPs)│
│  • Layout-aware parsing (preserves tables, multi-column text)       │
│  • Metadata per chunk: docID, section, effective date, authority    │
│  • Intentional conflict injection (8-10 doc pairs, superseded SOPs) │
└─────────────────────┬───────────────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│  LAYER 2 — RETRIEVAL (Hybrid)                                       │
│  Dense (vector) top-K  +  Sparse (BM25) top-K  →  RRF Fusion        │
│  → Metadata date filter  →  Cross-encoder reranker  →  top-k        │
│  → Temporal priority: newest-valid-policy wins                      │
└─────────────────────┬───────────────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│  LAYER 3 — AGENTIC CONTROL (LangGraph State Machine)                │
│  Planner/Decomposer → Tool Router → Grader/Reflector → Synthesizer  │
│  (bounded self-reflection loop, max_iterations = 3)                 │
└─────────────────────┬───────────────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│  LAYER 4 — ASSURANCE (Guardrails)                                   │
│  • Inline chunk-level citations [DocID, Sec, Date]                  │
│  • Post-generation entailment/faithfulness check                    │
│  • Abstention: "Insufficient verified evidence" (> = 90% accuracy)  │
│  • Structured JSON execution trace                                  │
└─────────────────────────────────────────────────────────────────────┘
                      ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         FINAL ANSWER + CITATIONS                    │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 4. Module Design & Implementation Specification

### 4.1 Knowledge Corpus Construction (`src/ingestion/`)

| Requirement | Specification |
|-------------|---------------|
| Corpus size | 40-60 authentic documents |
| Formats | PDF (clinical guidelines), HTML/CSV (drug tables), DOCX/Markdown (SOPs) |
| Conflict injection | 8-10 document pairs where newer update modifies/revokes older dosage limit |
| Parsing | Layout-aware (preserve tables, multi-column); attach metadata: docID, section, effective date, authority level |
| Chunking | Table-aware chunking; each chunk carries rich metadata |

### 4.2 Hybrid Retrieval & Reranking (`src/retrieval/`)

1. **Dense retrieval:** Vector embeddings (e.g., `all-MiniLM-L6-v2` via sentence-transformers) → top-K
2. **Sparse retrieval:** BM25 (rank-bm25) → top-K
3. **Fusion:** Reciprocal Rank Fusion (RRF) or tunable convex combination
4. **Filtering:** Metadata filter (effective date, document category)
5. **Reranking:** Cross-encoder (e.g., `cross-encoder/ms-marco-MiniLM-L-6-v2`)
6. **Temporal priority:** Newest-valid-policy wins when conflicts detected

### 4.3 Agentic Control Loop (`src/agents/`) — LangGraph

| Node | Responsibility |
|------|----------------|
| **Query Planner & Decomposer** | Classify query (simple/multi-hop/temporal/out-of-scope); decompose into atomic sub-queries |
| **Tool-Use & Retrieval Router** | Select hybrid search / table lookup (SQL/Pandas for dosage calc) / date filter |
| **Relevance & Conflict Grader** | Evaluate evidence sufficiency & temporal validity; trigger reformulation if low confidence |
| **Grounded Synthesizer & Citation Verifier** | Generate answer with inline citations [DocID, Sec, Date]; entailment check; abstain if unsupported |

**Control flow:** Linear with bounded self-reflection loop (`max_iterations = 3`). If grader rejects evidence → reformulate query → re-retrieve (up to 3 times) → else synthesize.

### 4.4 Assurance Layer (`src/assurance/`)

- Citation verifier: every claim mapped to a retrieved chunk; unsupported claims blocked
- Faithfulness check: RAGAS / NLI entailment between answer and evidence
- Abstention policy: off-corpus drugs or unverified scenarios → "Insufficient verified evidence" (≥ 90% abstention accuracy)
- Observability: structured JSON execution trace (planned sub-queries, tool invocations, scores, reflection decisions, token/latency metrics)

---

## 5. Engineering Constraints & Non-Functional Requirements

| Constraint | Target |
|------------|--------|
| P95 latency (multi-hop) | < 12.0 seconds |
| P95 latency (single-hop) | < 4.0 seconds |
| Compute/cost | Open-weights models (Ollama/vLLM) or < 4,500 tokens/query average |
| Loop safety | Bounded iterations (max 3) to prevent runaway execution |
| Abstention accuracy | ≥ 90% on unanswerable/out-of-scope queries |

---

## 6. Evaluation & Ablation Protocol

### Golden Evaluation Dataset (50 Q&A-Evidence triplets)

| Category | Count | Description |
|----------|-------|-------------|
| Single-hop factual | 15 | Direct lookup from one document/chunk |
| Multi-hop cross-document synthesis | 15 | Reasoning across 2+ documents |
| Temporal conflict resolution | 10 | Older vs newer policies; newest valid wins |
| Unanswerable / out-of-scope traps | 10 | Off-corpus drugs; require correct abstention |
| **Total** | **50** | |

### Evaluation Dimensions & Target Metrics

| Dimension | Metric | Target |
|-----------|--------|--------|
| Retrieval Quality | Recall@5, MRR, nDCG@5 | ≥ 0.85 Recall@5 |
| Generation Faithfulness | RAGAS Faithfulness / NLI Entailment | ≥ 0.92 |
| Answer Correctness | Exact Match (Tables) & LLM-as-Judge | ≥ +20% over Naive Baseline |
| Operational Efficiency | P50/P95 Latency, Tokens/Query | P95 < 12.0s; bounded loops |

### Configurations compared
- **Baseline 1:** Naive Dense RAG
- **Target:** Full Agentic Hybrid RAG

---

## 7. Project Milestones (2 Weeks)

| Week | Milestone | Deliverables |
|------|-----------|-------------|
| Week 1 | **M1 — Corpus Curation & Ingestion** | Raw/processed corpus, schema design, chunking rationale, Golden Dataset (50 Q&A pairs) |
| Week 1 | **Hybrid Retrieval & Baseline RAG** | Dense + sparse indexing, metadata filtering, Naive RAG baseline benchmark |
| Week 2 | **M2 — Agentic Control Graph & Guardrails** | Query planner, tool router, self-reflection grader, temporal resolver, citation verifier |
| Week 2 | **Ablation, Report & Demo** | Git repo (Docker/reproducible), UI/CLI with trace viewer, IEEE-style report (8-10 pages) |

---

## 8. Assessment Rubric Mapping (100 Marks)

| Criterion | Weight | Exemplary (85-100%) |
|-----------|--------|---------------------|
| Hybrid Ingestion & Retrieval Engineering | 20% | Preserves tables & temporal metadata; hybrid RRF + reranking outperforms single-index |
| Agentic Architecture & Control Flow | 30% | Clean state machine with decomposition, tool routing, bounded self-reflection, graceful error handling |
| Temporal Reasoning & Hallucination Guardrails | 20% | Resolves superseded policies, enforces inline citations, accurate abstention |
| Empirical Evaluation & Ablation Analysis | 20% | Rigorous 50-question benchmark; Naive vs Hybrid vs Agentic; error taxonomy + latency/cost plots |
| Code Quality, Traceability & Defense | 10% | Modular, reproducible codebase with JSON traces; articulate defense of trade-offs |

---

## 9. Directory Structure (Starter Implementation)

```
CEP_Solution/
├── CEP_Solution.md              # This solution document
├── diagrams/                    # Mermaid flow diagrams
│   ├── system_architecture.mmd
│   ├── agentic_control_graph.mmd
│   ├── hybrid_retrieval_pipeline.mmd
│   ├── temporal_conflict_resolution.mmd
│   ├── citation_verification_flow.mmd
│   └── end_to_end_query_flow.mmd
├── src/
│   ├── __init__.py
│   ├── main.py                  # CLI / FastAPI entry point
│   ├── config.py                # Settings (paths, models, thresholds)
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── parser.py            # Layout-aware PDF/DOCX/HTML parser
│   │   └── chunker.py           # Table-aware chunking + metadata attachment
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── dense.py             # Vector embedding search
│   │   ├── sparse.py            # BM25 search
│   │   ├── hybrid.py            # RRF fusion + metadata filter + reranker
│   │   └── reranker.py          # Cross-encoder reranking
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── state.py             # LangGraph state schema
│   │   ├── planner.py           # Query planner & decomposer
│   │   ├── router.py            # Tool-use & retrieval router
│   │   ├── grader.py            # Evidence & conflict grader (self-reflection)
│   │   └── synthesizer.py       # Grounded synthesizer & citation verifier
│   ├── assurance/
│   │   ├── __init__.py
│   │   ├── citations.py         # Claim-level citation verification
│   │   ├── temporal.py          # Temporal conflict resolution
│   │   └── trace.py             # JSON execution trace logger
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── golden_dataset.py    # 50 Q&A-evidence triplets
│   │   └── metrics.py           # Recall@5, MRR, faithfulness, latency
│   └── utils/
│       ├── __init__.py
│       └── helpers.py
├── data/
│   ├── corpus/                  # 40-60 source documents
│   └── processed/               # Chunks + metadata
├── tests/
├── requirements.txt
├── Dockerfile
├── README.md
└── golden_dataset.json          # 50 evaluation triplets
```

---

## 10. How to Use This Solution

1. **Read `CEP_Solution.md`** — full design baseline matching your Word document requirements
2. **Open the `.mmd` diagram files** in any Mermaid live editor (mermaid.live) or VS Code with Mermaid extension to view/export flow diagrams as PNG/SVG
3. **Copy `src/` starter code** into your project and implement each module following the specifications
4. **Build `data/corpus/`** with 40-60 healthcare documents and inject 8-10 temporal conflict pairs
5. **Run evaluation** on the 50-question golden dataset and compare Naive vs Agentic RAG
6. **Write your IEEE-style report** (8-10 pages) using the rubric and ablation results

---

## 11. Key Design Decisions (for your technical report defense)

| Decision | Rationale |
|----------|-----------|
| Hybrid dense + sparse + RRF | Dense captures semantics; BM25 captures exact drug codes/dosages; RRF fuses without tuning weights |
| Cross-encoder reranker | Improves precision over bi-encoder alone; critical for tabular contraindications |
| Bounded self-reflection (max 3) | Prevents infinite loops and runaway token cost/latency |
| Newest-valid-policy temporal rule | Directly addresses "superseded SOP" failure mode in healthcare |
| Claim-level citation + abstention | Meets zero-hallucination requirement for clinical safety |
| JSON execution trace | Satisfies observability/traceability requirement for defense |

---

*End of CEP Solution. This document is aligned with the CEP_AI_Agentic_RAG_Undergraduate baseline (IE-473, CLO-3/PLO-3, Washington Accord OBE attributes WP1-WP7).*
