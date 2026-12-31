# gama-lite: hybrid Bosnian RAG + deterministic ELIZA verification + canonical tool SFT for a 2.4B model

[![License: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-blue)](LICENSE)
[![Report: CC BY 4.0](https://img.shields.io/badge/report-CC%20BY%204.0-lightgrey)](docs/STAGE_C_REPORT.md)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25839416.svg)](https://doi.org/10.5281/zenodo.25839416)

**Article:** https://dev.to/renatoschustdot/gama-lite-hybrid-bosnian-rag-deterministic-eliza-verification-and-canonical-tool-sft-1cem · **Zenodo DOI:** [10.5281/zenodo.25839416](https://doi.org/10.5281/zenodo.25839416)

Engineering report, reproducible scripts, a small offline RAG orchestrator (`gama_lite`) and a synthetic canonical tool-call dataset for a Bosnian/BCS from-scratch 2.4B model. **Scope and caveats are stated explicitly** — this is a measured engineering artifact, not a state-of-the-art claim.

## What is inside

- **`gama_lite/`** — offline RAG orchestrator: embed → Qdrant (BQ + rescore) → RAG v3 prompt → llama.cpp/Ollama → ELIZA verifier → answer + `citations` + `trace`; CLI, minimal HTTP/HTML chat facade (`http_server.py`, `chat.html`), 24 unit tests (`tests/test_orchestrator.py`)
- **`scripts/`** — scripts used to build and evaluate Stage C:
  - `build_bm25_fts.py` — SQLite FTS5 BM25 index over 10M chunks
  - `reembed_cls.py` — CLS re-embedding of 10M chunks (bge-m3)
  - `import_qdrant_cls.py` — Qdrant import (1024d fp16 on_disk, BQ always_ram, HNSW RAM)
  - `retrieve_v3_cls.py`, `hybrid_retrieve_v4.py`, `hybrid_in_corpus_v5.py` — dense-only vs hybrid (BM25 exact phrase + dense, RRF) retrieval evaluation
  - `verify_v5_local.py`, `verify_oracle_v5.py` — local evaluation with the ELIZA verifier
  - `make_canonical_tool_sft.py` — generates the 2,020-row synthetic canonical tool-call SFT dataset
  - `build_distil_sft_v9.py` — assembles the v9 SFT mix (recipe)
- **`dataset/canonical_tool_sft.jsonl`** — 2,020 synthetic Bosnian tool-call examples in the exact eval format (`Sistem: … <tool_call>{"name":…,"arguments":{…}}</tool_call>`): reminders, calendar, meetings, appointments, tasks, email (`naslov/primaoc/poruka`), notifications (`poruka`), SMS, weather. Apache-2.0 (original synthetic text).
- **`docs/STAGE_C_REPORT.md`**, **`docs/STAGE_C_SCORECARD.md`** — full report, tables, limitations, reproduction notes
- **ELIZA-BOX verifier package:** [github.com/gamai-io/eliza-box](https://github.com/gamai-io/eliza-box) (v1.1.0)

## Key measured results (all with code and raw JSON/JSONL in the companion workspace; numbers reproduced in docs)

### Hybrid retrieval vs dense-only (in-corpus rare-entity set, n=53, FTS df ≤ 8)
| Retriever | hit@1 | hit@5 | answer-in-top1 |
|---|---:|---:|---:|
| Dense only (Qdrant v2, bge-m3 CLS, BQ + rescore os=3) | 1.9% | — | — |
| **Hybrid (FTS5 BM25 exact phrase + dense, RRF)** | **67.9%** | **83.0%** | **73.6%** |

Also: fixing the 10M index from mean pooling to bge-m3 CLS (self-search 1.0045 → 0.69 diagnostic; BQ+rescore os=3 94–96% recall@10 on 60k subset); generic-entity queries (n=100) remain a weakness of dense retrieval (dense 0%, hybrid 6%) — query ambiguity, not index failure.

### Reader / verifier (53 in-corpus queries, hybrid top-1 context)
| Model | raw answer | raw citation | raw joint | ELIZA verified joint | ELIZA accepted |
|---|---:|---:|---:|---:|---:|
| 2.4B v9 (chat/tool, RAG v3 init) | 4/53 | 17/53 (32.1%) | 2/53 | 3/53 (5.7%) | 32/53 |
| 2.4B RAG v3 | 6/53 | 20/53 (37.7%) | 2/53 | 4/53 (7.5%) | 32/53 |
| **2.4B reader v10** (extractive QA SFT) | 6/53 | **48/53 (90.6%)** | 6/53 | 5/53 (9.4%) | **46/53** |

Oracle-context ablation (gold chunk, same 53 queries): v10 citation **50/53 = 94.4%**, exact gold sentence 7/53 (13.2%); v9 citation 20/53; rag_v3 23/53. The strict exact-answer metric is harsh on the ambiguous prompt “Šta se prema tekstu navodi o pojmu X?”; the model often extracts another valid grounded sentence from the same chunk. ELIZA fuzzy citation repair handles leading-zero / one-character ID typos.

### Canonical tool SFT (2.4B, heldout 360, grounded 300)
| Model | Heldout micro/macro | TOOL (n=20) | Grounded micro/macro |
|---|---:|---:|---:|
| 2.4B distil v3 | 51.9 / 50.2 | 5/20 (25%) | 85.0 / 90.9 |
| **2.4B v9 (canonical tool SFT)** | **52.2 / 53.8** | **12/20 (60%)** | 85.0 / 90.9 |

v9 recipe: init `sft_2p4b_distil_v3`, 12,122 rows = 6,503 v3 distil teacher rows + **2,020 canonical tool rows** + 3,500 replay; 350 steps, LR 4e-6, warm 40, assistant-only loss on `Korisnik:/Asistent:` format. **Caveat:** TOOL n=20 → ±10 pp noise; a larger tool eval (≥100) is required before strong generalization claims.

## What this does NOT claim
- Not state-of-the-art; small evaluation sets (n=53, 100, 20), single run; exact-answer metric on ambiguous prompts; synthetic oracle sets.
- DocQA Wikipedia documents are not in the 10M corpus (expected retrieval mismatch).
- The published synthetic dataset contains no teacher-model outputs; the full v9 mix includes teacher outputs (Qwen3.5/3.8/Qwen4/DeepSeek API max/Holo) whose redistribution licenses should be reviewed separately.
- No model weights are in this repository. Model GGUF conversion is a separate step.

## Reproduction
```bash
python3 -m unittest discover -s tests -q      # 24 tests, mock embedder/Qdrant/LLM
python3 scripts/make_canonical_tool_sft.py    # rebuild 2,020-row dataset
```
The scripts reference paths on the original machine (`/root/work/...`); adapt paths for a new environment. Full report: [`docs/STAGE_C_REPORT.md`](docs/STAGE_C_REPORT.md) · scorecard: [`docs/STAGE_C_SCORECARD.md`](docs/STAGE_C_SCORECARD.md).

## License
Code and synthetic dataset: Apache-2.0. Report/docs: CC BY 4.0. See `LICENSE`.
