"""CAPE: Spherical Caps of Accumulated Query Experience for Continual Retrieval.

A training-free layer on top of an existing retriever. Each verified query and
its meaning-preserving rewrites are summarised as one spherical cap (mu, r) on
the unit sphere of the query encoder:

    mu = normalize(mean(P))          P = {query} U {rewrites}, unit vectors
    c  = P @ mu                      cosine of each point to the centre
    r  = mean(c) - sigma * std(c)    radius as a cosine floor (sigma = 2)

A test embedding x is inside cap j iff  x @ mu_j >= r_j.  The gold targets of
the caps that contain x are promoted to the top of the base ranking, ordered by
margin (x @ mu_j - r_j) and capped at `promote_cap` targets; the rest of the
list is the base ranking unchanged. A query outside every cap gets the base
ranking exactly.

Caps with the same gold-target set whose centres satisfy mu_a @ mu_b >= gamma
are merged: the centre becomes the renormalised running mean and the radius
min(r_a, r_b), the wider cone.

Pure NumPy; the encoder is never updated.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Hashable, Iterable, Mapping, Sequence

import numpy as np

__all__ = ["fit_caps", "rank_over_base", "rank_query"]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v) + 1e-9)


def fit_caps(
    tasks: Iterable[tuple[Hashable, Iterable[Hashable]]],
    query_vecs: Mapping[Hashable, np.ndarray],
    rewrite_vecs: Mapping[Hashable, np.ndarray],
    sigma: float = 2.0,
    merge_thresh: float = 0.9,
    max_rewrites: int | None = 40,
) -> list[tuple[np.ndarray, float, frozenset]]:
    """Fit one cap per verified query, then merge same-target near-duplicates.

    tasks         iterable of (query_id, gold_target_ids) for verified queries.
    query_vecs    query_id -> (d,) embedding of the query itself.
    rewrite_vecs  query_id -> (m, d) embeddings of its rewrites (may be absent).
    sigma         radius r = mean(cos) - sigma * std(cos)  (paper: 2).
    merge_thresh  gamma; same-gold caps with mu_a @ mu_b >= gamma merge (paper: 0.9).
    max_rewrites  at most this many rewrites per query are used (paper: 40).

    Returns a list of (mu, r, gold_set).
    """
    caps = []
    for qid, gold in tasks:
        gold = frozenset(gold)
        if not gold:
            continue
        pts = []
        rw = rewrite_vecs.get(qid)
        if rw is not None and len(rw):
            pts.append(np.asarray(rw)[:max_rewrites] if max_rewrites else np.asarray(rw))
        q = query_vecs.get(qid)
        if q is not None:
            pts.append(np.asarray(q)[None, :])
        if not pts:
            continue
        P = np.concatenate(pts, axis=0)
        Pn = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-9)
        mu = _unit(Pn.mean(axis=0))
        cos = Pn @ mu
        r = float(cos[0]) if len(cos) < 2 else float(cos.mean() - sigma * cos.std())
        caps.append([mu.astype(np.float32), r, gold])

    by_gold = defaultdict(list)
    for c in caps:
        by_gold[c[2]].append(c)
    merged = []
    for gold, group in by_gold.items():
        kept = []                                  # [mu, r, n_absorbed]
        for mu, r, _ in group:
            hit = next((k for k in kept if float(mu @ k[0]) >= merge_thresh), None)
            if hit is None:
                kept.append([mu.copy(), r, 1])
            else:
                n = hit[2]
                hit[0] = _unit((hit[0] * n + mu) / (n + 1)).astype(np.float32)
                hit[1] = min(hit[1], r)
                hit[2] = n + 1
        merged.extend((mu, r, gold) for mu, r, _ in kept)
    return merged


def stack_caps(caps):
    """(MU (k,d), R (k,), golds list) from the output of fit_caps."""
    if not caps:
        return np.zeros((0, 0), np.float32), np.zeros(0, np.float32), []
    return (np.stack([c[0] for c in caps]),
            np.asarray([c[1] for c in caps], np.float32),
            [c[2] for c in caps])


def rank_over_base(
    x: np.ndarray,
    MU: np.ndarray,
    R: np.ndarray,
    golds: Sequence[frozenset],
    base_scores: np.ndarray,
    target_ids: Sequence[Hashable],
    promote_cap: int = 5,
    k: int = 50,
) -> tuple[list, bool]:
    """Re-rank one query on top of ANY base retriever.

    x            (d,) unit query embedding (same encoder as the caps).
    MU, R, golds caps from stack_caps(fit_caps(...)).
    base_scores  (n,) base-retriever scores over target_ids (dense, hybrid, ...).
    Returns (top-k target ids, whether x fell inside at least one cap).
    """
    in_pool = set(target_ids)
    head, seen, hit = [], set(), False
    if MU.shape[0]:
        cos = MU @ x
        inside = np.where(cos - R >= 0.0)[0]
        hit = inside.size > 0
        for j in inside[np.argsort(-(cos[inside] - R[inside]))]:
            for s in golds[j]:
                if s in in_pool and s not in seen:
                    seen.add(s); head.append(s)
                    if len(head) >= promote_cap:
                        break
            if len(head) >= promote_cap:
                break
    n = min(k + len(seen) + 5, len(target_ids))
    part = np.argpartition(-base_scores, n - 1)[:n]
    for j in part[np.argsort(-base_scores[part])]:
        s = target_ids[j]
        if s not in seen:
            seen.add(s); head.append(s)
            if len(head) >= k:
                break
    return head, hit


def rank_query(x, MU, R, golds, target_emb, target_ids, promote_cap=5, k=50):
    """rank_over_base with a dense base: cosine of x to (n, d) unit target embeddings."""
    return rank_over_base(x, MU, R, golds, target_emb @ x, target_ids, promote_cap, k)
