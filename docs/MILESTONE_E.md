# Milestone E — RAG application and development evaluation

**Status:** Implemented locally. The development checks below cover the project documentation only.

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
| E5 document retrieval diagnostic (24 questions) | Exact anchor hit@1 **7/24**, hit@3 **16/24 (66.7%)**, hit@6 **20/24 (83.3%)** | Marker retrieval, not fully annotated passage Recall@k |
| E5 manually authored verifier pilot (12 candidates) | **10/12** correct, **4/6** unsupported detected | Small diagnostic; not generalization estimate |
| E5 natural Gemini responses (8 prompts) | **5** substantive correct answers, **3** evidence-appropriate abstentions; verifier approved all **8** and review found no unsupported answers | Assistant-reviewed development set; no observed advantage for verifier on natural Gemini answers |
| E5 five paired artificial mutations (10 candidates) | **7/10** correct, **2/5** unsupported mutations caught; **3/5** false approvals | Developer-created stress test; not an independent held-out accuracy estimate |
| E5 single-load verifier parity (10 candidates) | Labels **10/10** match, input tokens **10/10** match; wall time **158.297 s** repeated loads vs **37.01 s** single load | Same example set, 4.28× batch speedup; retains both correct and incorrect labels |
| Live session (two different questions) | **20.52 s** first request, **1.16 s** second request | Cold/warm illustration, not a controlled latency benchmark |

## Known limitations

- Three of five numerical or attribution mutations passed the gate. The stress pairs change details such as the validation group count from 125 to 150. A correct number attached to the wrong split or model can still mislead readers. In particular, `SUPPORTED` is an imperfect model prediction.
- The E5 development examples and stress mutations were inspected and used during development and must not be represented as independent held-out evidence.
- Choosing a fixed `k=6` can exceed the verifier's **1,152-token** input ceiling. The existing verifier rejects oversized prompts; token-budget-aware evidence selection is not implemented yet.
- A grounded or suitably abstaining answer may still fail to provide a useful answer when the requested fact is absent from retrieved passages.
- The vector index is rebuilt each time the graph is constructed; the verifier worker lasts only for the local session. No durable index, hosted service, authentication, concurrency management, or production monitoring is provided.
- `README.md` and `docs/REPRODUCIBILITY.md` are the only RAG documents indexed, and no generalization to arbitrary corpora is claimed.

## Local operation on Windows

Use Python 3.11 and PowerShell from the repository root. Reserve `.venv` for CUDA. The README uses `venv` for isolated CPU tests. Keep existing research environments intact.

On a fresh checkout, create the GPU environment below. The recorded setup used CUDA PyTorch 2.11.0+cu128 and Transformers 5.22.2. It requires compatible NVIDIA hardware and drivers.

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
& .\.venv\Scripts\python.exe -m pip install transformers==5.22.2 -r requirements-qlora.txt
```

Place the [published adapter](https://huggingface.co/amp1414/ragtruth-smollm3-3b-qlora) configuration and weights directly in `results/milestone_c/natural_1epoch/adapter_final/` on a fresh checkout. Preserve any existing locked adapter. The worker loads the pinned SmolLM3 base model and tokenizer from the Hub or local cache. The first run also needs MiniLM embedding files.

Create a separate CPU/API environment and activate it for the remaining commands.

```powershell
py -3.11 -m venv ..\rag-reliability-lab-e-venv
& ..\rag-reliability-lab-e-venv\Scripts\Activate.ps1
python -m pip install -r requirements-milestone-e.txt
python -m pip check
```

Set `GOOGLE_API_KEY` through your secret manager or use a masked PowerShell prompt. Gemini receives the question and retrieved text. Use only material suitable for that API.

```powershell
$env:GOOGLE_API_KEY = [System.Net.NetworkCredential]::new('', (Read-Host 'Gemini API key' -AsSecureString)).Password
python app/run_rag_session.py
```

The default session asks two questions. Pass quoted questions as separate arguments to customize it. The client sends one JSON line per question to the same worker and waits up to 180 seconds per reply. It removes the Gemini key from the worker environment. Closing the session ends the worker. The one-shot path loads the verifier separately for each call.

## Development checks

The first three commands validate public fixtures offline. They check the 24 retrieval anchors, six paired verifier groups and eight end-to-end questions against the indexed documents.

```powershell
python eval/scripts/evaluate_retrieval_benchmark.py --check
python eval/scripts/evaluate_verifier_pilot.py --check
python eval/scripts/evaluate_e2e_pairs.py --check
```

Use a fresh checkout for new runs. Reports under `results/milestone_e/` can be overwritten or resumed. The retrieval run needs CPU embeddings, the pilot needs the GPU verifier, and the paired run also calls Gemini.

```powershell
python eval/scripts/evaluate_retrieval_benchmark.py
python eval/scripts/evaluate_verifier_pilot.py
python eval/scripts/evaluate_e2e_pairs.py --run
```

The paired run compares one candidate before and after verification. Review each answer against its retrieved evidence. The assistant review JSON and review sheet in `eval/milestone_e/` describe the original run. New generations need fresh judgments.

Stress evaluation requires the matching local Gemini report. Parity requires the completed stress report. Use the checks first, then run inference only with compatible inputs.

```powershell
python eval/scripts/evaluate_e2e_stress.py --check
python eval/scripts/evaluate_e2e_stress.py --run
python eval/scripts/evaluate_worker_parity.py --check
python eval/scripts/evaluate_worker_parity.py
```

The recorded numbers predate the documentation changes in this refactor. The [preserved snapshot](https://github.com/amp1414/rag-reliability-lab/tree/d4bdb366dac48da71f011f87781977aeea92d761) retains the earlier corpus. Editing either indexed document can change chunk boundaries, rankings and token counts. Gemini responses can vary. Original reports and predictions remain local, so a fresh run may not satisfy historical checksum or mutation checks.
