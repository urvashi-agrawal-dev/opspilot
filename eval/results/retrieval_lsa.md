Embedder: `lsa:tfidf-svd` · 44 answerable + 8 unanswerable questions · top-k = 5

| Chunking | Retrieval | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Abstains on unanswerable | False abstains |
|---|---|---|---|---|---|---|---|---|
| fixed | bm25 | 32 | 64% | 86% | 89% | 0.747 | 50% | 11% |
| fixed | dense | 32 | 43% | 73% | 89% | 0.603 | 62% | 18% |
| fixed | hybrid | 32 | 52% | 82% | 91% | 0.672 | 62% | 14% |
| heading | bm25 | 61 | 52% | 77% | 86% | 0.658 | 50% | 11% |
| heading | dense | 61 | 48% | 66% | 77% | 0.579 | 62% | 25% |
| heading | hybrid | 61 | 50% | 70% | 86% | 0.625 | 62% | 18% |
| packed | bm25 | 31 | 59% | 84% | 89% | 0.717 | 50% | 11% |
| packed | dense | 31 | 52% | 73% | 89% | 0.651 | 62% | 18% |
| packed | hybrid | 31 | 57% | 82% | 91% | 0.695 | 50% | 14% |
