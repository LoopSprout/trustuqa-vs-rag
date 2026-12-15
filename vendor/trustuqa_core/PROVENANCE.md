# Vendor provenance

These four files are copied **unmodified** from the official TrustUQA repository:

- Repository: https://github.com/zjukg/TrustUQA
- Commit: `c54e2c5` (2025-01-06, "add csv2CG")
- Source directory: `structllm/`

| file | role in upstream repo |
|---|---|
| `cg.py` | Condition Graph structure and execution engine (`search_node` / `search_condition` / `get_information` / set ops / count / mean ...) |
| `translate2CGdata.py` | Table / KG / temporal KG -> Condition Graph translators (`csv2CG`, `_kg2CG_`, `_temp2CG_`) |
| `format_.py` | helpers used by `cg.py` (string -> number conversion etc.) |
| `llmfunction.py` | upstream LLM-function fallback (kept for reference only; our loader substitutes a guard module so fallback calls can be counted) |

## Why copy instead of importing the whole package?

Upstream `structllm/__init__.py` imports heavy / OS-specific modules
(`torch`, `sentence_transformers`, `chromadb`, `openai`, `fcntl`, ...).
This experiment only needs the deterministic CG translation + execution core.
`src/trustuqa_adapter.py` loads these files as a synthetic package and replaces
`llmfunction` with a guard that raises `FallbackInvoked`, so the actual
condition-graph logic and query execution are the upstream implementation.

## Note on license

As of the cloned commit, the upstream repository had **no LICENSE file**.
These files are used here for local academic course research only; do not
redistribute them as a standalone package without checking with the authors.
