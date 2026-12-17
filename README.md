# When does RAG fail in Turkish?

This project compares three ways to find evidence for 58 Turkish questions across 54 health articles from Turkish Wikipedia. Each method searches the same passages. The experiment varies the passage length and measures how often the first five results contain the reference evidence.

## Results

**Multilingual E5 found the evidence for 46 of 58 questions (79.3%)** with a limit of 512 tokens per passage. Of the 12 misses, seven retrieved the right article but missed the reference passage. Five missed the article entirely.

| Retrieval method | 128 tokens | 256 tokens | 512 tokens |
| --- | ---: | ---: | ---: |
| BM25 | 21/58 (36.2%) | 31/58 (53.4%) | 37/58 (63.8%) |
| Multilingual E5 small | 40/58 (69.0%) | 43/58 (74.1%) | 46/58 (79.3%) |
| Reciprocal rank fusion | 33/58 (56.9%) | 38/58 (65.5%) | 42/58 (72.4%) |

The table shows evidence Recall@5. A question counts once if at least one of the first five passages contains the full reference span in the correct article. Equivalent wording can fall outside this rule.

Longer passages also give the retriever more text per question. With a **fixed budget of 1,024 E5 tokens** and as many whole passages as fit, E5 found evidence for **45, 41 and 36** questions at the three increasing passage sizes. The preferred size therefore depends on how much text the system can return.

See the [nine retrieval runs](results/summary.csv), [per-question results](results/per_question.csv), [paired comparisons](results/paired.csv) and [token budget experiment](results/sensitivity/budget_summary.csv).

## Method

- The human-written split of [Turkish RAG Eval](https://huggingface.co/datasets/RizgarOzan/turkish-rag-eval/tree/d166363bd8d906154b56fbb7009787f2a8591fbe) by Rızgar Ozan includes 27 target articles and 27 distractors. The source dataset credits Turkish Wikipedia contributors and uses [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- Text is normalized to Unicode NFC with repeated whitespace collapsed. Passages use a target overlap of 32 tokens. The length limit includes the E5 prefix and special tokens.
- BM25 uses Turkish lowercasing. [Multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small) uses normalized 384-dimensional vectors and exact FAISS search. Reciprocal rank fusion combines both rankings with a constant of 60.
- Mean reciprocal rank uses the full ranking. Paired comparisons resample target articles to keep questions about the same article together.

## Answer generation and remaining work

[Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) generated 522 answers using the [same Turkish prompt](protocol/prompt.txt) and five passages per question. In the [generation summary](results/generation/run_summary.csv), 65 answers used the exact abstention phrase “Yeterli kanıt yok.” and 437 contained a passage marker.

A marker alone cannot establish whether the passage supports the claim. Answer accuracy and evidence support still need human review. The [review protocol](protocol/review.md) specifies 12 sampled questions across all nine settings. The results apply to this small, single-domain collection.

## Repository layout

| Folder | Contents |
| --- | --- |
| [turkish_rag/retrieval](turkish_rag/retrieval) | Data preparation, ranking, token budget analysis and the evidence viewer |
| [turkish_rag/generation](turkish_rag/generation) | Model setup, local answer generation, checks and the answer viewer |
| [protocol](protocol) | Input checksums, the Turkish prompt and the review procedure |
| [results](results) | Retrieval scores, sensitivity tables and the generation summary |
| [tests](tests) | Unit tests and checks against the experiment files |

## Reproduce the experiment

The retrieval run uses Windows x64, Python 3.12, uv, curl.exe and CPU PyTorch. Run these commands in PowerShell from the repository root.

```powershell
uv venv --python 3.12
uv pip install --index https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match --index-url https://pypi.org/simple -r requirements.txt
.\.venv\Scripts\python.exe -m turkish_rag
```

The pipeline downloads the dataset and encoder, verifies [SHA-256 checksums](protocol/inputs.sha256.json), builds passages, evaluates retrieval, runs tests and creates an offline browser at `results/incele.html`. Repeating the run updates the result tables in place.

For a quick check of the published tables and scoring functions, run `.\.venv\Scripts\python.exe -m unittest -v` after installing dependencies. Tests that need local passages or answer records are skipped until those files exist.

Optional GPU generation uses llama.cpp and an NVIDIA GPU. Follow the [generation protocol](protocol/generation.md) after retrieval. The script checks the exact passage and ranking hashes before starting. Model weights, article text and individual model answers stay local.
