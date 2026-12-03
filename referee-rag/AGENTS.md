# referee-rag: project context

Portfolio RAG app over the IFAB Laws of the Game 2026/27 plus Circulars 33 and 34, with citations and a built-in eval. Plan: baseline RAG -> run evals and store results -> add advanced techniques one at a time -> re-run evals.
Stack: Python, uv, FastAPI, LangChain, LangGraph, LangSmith, Qdrant.

## Rules
- data/ is never committed. Never put IFAB text in code, tests, docs or commits. Show max 40 lines of document text at a time.
- Work step by step; show real output; wait for my confirmation.
- Every RAG technique is a config flag. Never tune on golden items with split="test".
- Never claim something works unless you ran it and showed the real output.

## State
- Book PDF: "Laws of the Game 2026_27_double pages.pdf" (131 PDF pages, 262 sides). Circulars are single pages.
- Step 0 done. data/processed/page_law_map.json maps sides to Laws 1-17 (Law 1 starts side 45 ... Law 17 starts side 149).
- Side ranges: cover 1-6, contents 7-8, About the Laws 9-16, Notes and modifications 17-44, Laws 45-150, VAR protocol 151-162, FIFA Quality Programme 163-166, Law changes 167-194, Glossary 195-208, Practical guidelines 209-240, blank Notes pages 241-262.
- Markdown has markers like "<!-- page:58 side:right -->" that can split lists; the cleaner joins text across them but records page numbers.
- Notes and modifications has unnumbered headings (protocols). Sub-headings like Introduction/Procedure repeat across protocols, and "Law 5. The Referee / 5.3 ..." lines inside sin-bin, return-substitute and concussion-substitute guidelines are cross-references, not sections.
- Numbered section counts per Law (verified): L1=14, L2=3, L3=10, L4=6, L5=7, L6=7, L7=5, L8=2, L9=2, L10=3, L11=4, L12=5, L13=3, L14=3, L15=2, L16=2, L17=2.
- eval/golden_set.jsonl: 60 questions (do not edit without telling me).
- Advanced stack: `rerank_v1` -> `decomp_v1` -> `crossref_v1` -> `verify_v1`; the fixed five-node graph records disabled techniques as skipped.
- Isolated dev index: `data/qdrant_local_dev`; set `QDRANT_LOCAL_PATH` for local retrieval/evaluation and do not use `data/qdrant_local`.
