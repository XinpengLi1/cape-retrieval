# CAPE

Code for **CAPE: Spherical Caps of Accumulated Query Experience for Continual Retrieval**.

CAPE is a training-free layer on top of an existing retriever. Each verified query and its
meaning-preserving rewrites are stored as one spherical cap in query space. A new query
inside a cap promotes that cap's targets; a query outside every cap keeps the base ranking.

## Install

```bash
pip install numpy
```

## Usage

All vectors must come from the same query encoder and be L2-normalised
(the paper uses Qwen3-Embedding-8B).

```python
import numpy as np
from cape import fit_caps, stack_caps, rank_over_base, rank_query

# 1. Verified history: (query_id, gold target ids)
tasks = [("q1", ["tool_a"]), ("q2", ["tool_b", "tool_c"])]
query_vecs   = {"q1": v1, "q2": v2}          # query_id -> (d,)
rewrite_vecs = {"q1": R1, "q2": R2}          # query_id -> (m, d) rewrite embeddings

# 2. Build the memory
caps = fit_caps(tasks, query_vecs, rewrite_vecs,
                sigma=2.0, merge_thresh=0.9, max_rewrites=40)
MU, R, golds = stack_caps(caps)

# 3a. Re-rank on top of a dense retriever
top, hit = rank_query(x, MU, R, golds, target_emb, target_ids, promote_cap=5, k=10)

# 3b. ...or on top of any retriever (BM25, hybrid, fine-tuned, ...)
top, hit = rank_over_base(x, MU, R, golds, base_scores, target_ids, promote_cap=5, k=10)
```

- `x`: `(d,)` embedding of the new query
- `target_emb`: `(n, d)` embeddings of the targets; `target_ids`: their ids
- `base_scores`: `(n,)` scores of your own retriever over `target_ids`
- `top`: ranked target ids; `hit`: whether the query fell inside at least one cap

New verified queries can be added at any time by calling `fit_caps` again on the grown history.
}
