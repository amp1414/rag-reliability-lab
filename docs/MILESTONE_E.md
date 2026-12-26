# Milestone E — RAG application and development evaluation

**Status:** Local application and development evaluation implemented; public-release validation and documentation synchronization remain to be completed.

## Architecture

The application (`app/rag_graph.py`) builds an in-memory vector index from `README.md` and `docs/REPRODUCIBILITY.md` with 700-character chunks and 100-character overlap. It uses `sentence-transformers/all-MiniLM-L6-v2` for embedding and similarity retrieval (temporary development setting `k=6`). LangGraph nodes execute retrieval → Gemini generation → the separately fine-tuned SmolLM3-3B evidence-support classifier, then conditionally approve or abstain. Gemini is a generator; SmolLM3 is a binary verifier, **not** a factuality oracle.

`app/run_rag_session.py` uses `app/verifier_client.py` and `app/verify_batch.py` so the GPU verifier is loaded once per session. The GPU-specific `.venv` remains separate from the CPU/LangChain/Gemini application environment. The original one-shot verifier path is retained for comparison.

## Decisions and failure handling

| Verifier label | LangGraph node | `outcome` | Existing `decision` field |
| --- | --- | --- | --- |
| `SUPPORTED` | `approve` | `APPROVED` | `RETURN` |
| `UNSUPPORTED` | `abstain` | `REJECTED` | `ABSTAIN` |
| `INVALID` or verifier failure | `verification_error` | `VERIFICATION_ERROR` | `ABSTAIN` |

The new `outcome` field distinguishes a genuine rejection from a verification failure. The original `decision` field remains unchanged for compatibility with development evaluation scripts. In either non-approved case, the candidate answer is not released. Errors before verification (for example, Gemini API failure) currently propagate as exceptions rather than being reported in `outcome`.

## Recorded experiments — do not interpret as independent production performance

| Experiment | Observed result | Interpretation |
| --- | --- | --- |
| Original A–D RAGTruth held-out (900 QA answers) | Trained verifier macro-F1 **0.8292**, unsupported recall **73.13%** | Original benchmark only; not an E5 result |
| E5 document retrieval diagnostic (24 questions) | Exact anchor hit@1 **7/24**, hit@3 **16/24**, hit@6 **20/24** | Marker retrieval, not fully annotated passage Recall@k |
| E5 manually authored verifier pilot (12 candidates) | **10/12** correct, **4/6** unsupported detected | Small diagnostic; not generalization estimate |
| E5 natural Gemini responses (8 prompts) | **5** substantive correct answers, **3** evidence-appropriate abstentions; verifier approved all **8** | Assistant-reviewed development set; no observed advantage for verifier on natural Gemini answers |
| E5 five paired artificial mutations (10 candidates) | **7/10** correct, **2/5** unsupported mutations caught; **3/5** false approvals | Developer-created stress test; not an independent held-out accuracy estimate |
| E5 single-load verifier parity (10 candidates) | Labels **10/10** match, input tokens **10/10** match; wall time **158.297 s** repeated loads vs **37.01 s** single load | Same example set, 4.28× batch speedup; retains both correct and incorrect labels |
| Live session (two different questions) | **20.52 s** first request, **1.16 s** second request | Cold/warm illustration, not a controlled latency benchmark |

## Known limitations

- The fine-tuned verifier can approve unsupported numerical or label-attribution claims; `SUPPORTED` is an imperfect model prediction.
- The E5 development examples and stress mutations were inspected and used during development and must not be represented as independent held-out evidence.
- Choosing a fixed `k=6` can exceed the verifier's **1,152-token** input ceiling. The existing verifier rejects oversized prompts; token-budget-aware evidence selection is not implemented yet.
- A grounded or suitably abstaining answer may still fail to provide a useful answer when the requested fact is absent from retrieved passages.
- The vector index is rebuilt each time the graph is constructed; the verifier worker lasts only for the local session. No durable index, hosted service, authentication, concurrency management, or production monitoring is provided.
- `README.md` and `docs/REPRODUCIBILITY.md` are the only RAG documents indexed, and no generalization to arbitrary corpora is claimed.

## Local operation

Start in the Milestone-E environment (`../rag-reliability-lab-e-venv/Scripts/python.exe` on the original developer workstation). Configure `GOOGLE_API_KEY` in the shell or a secure secret manager; do not commit API keys or `.env` files.

```powershell
python app/run_rag_session.py
```

GPU inference runs in the original local `.venv`; see `app/verifier_client.py` and `app/verify_batch.py`. The published Hugging Face LoRA adapter may be used for inference but does not include the original private training/evaluation artifacts.

## Release checklist

1. Run the smoke session and verify `OUTCOME: APPROVED` for the two known-supported questions; check failure routing with isolated synthetic state tests.
2. Run `python -m pytest -q` against the original A–D suite and `python -m compileall -q app`; do not modify or relock frozen A–D experiment artifacts.
3. Review `git status --short`, stage only safe source code, curated evaluation definitions, and documentation. Keep `.env`, raw RAGTruth data, adapters, and all `results/` output ignored.
4. Update the main README roadmap/table from **E planned** to **E local prototype implemented; development evaluation completed**; link this document, and update `docs/REPRODUCIBILITY.md` to distinguish A–D from E.
5. Publish a reviewed PR. Confirm the public checkout installs the documented Milestone-E dependencies and that CI still passes. Treat performance numbers as preliminary development results.
