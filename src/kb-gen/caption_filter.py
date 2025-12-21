"""Caption filtering with Sentence-BERT + TextRank.

This module removes redundant/irrelevant captions by ranking with TextRank
and de-duplicating using embedding similarity.
"""

from __future__ import annotations

import argparse
import json
import pickle
from typing import Dict, Iterable, List, Optional

import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer, util


def _normalize_caption(text: str) -> str:
    return " ".join(text.strip().split()).lower()


def _dedupe_exact(captions: Iterable[str]) -> List[str]:
    seen = set()
    result = []
    for caption in captions:
        normalized = _normalize_caption(caption)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(caption.strip())
    return result


def _textrank_scores(similarity: np.ndarray) -> np.ndarray:
    graph = nx.from_numpy_array(similarity)
    scores = nx.pagerank_numpy(graph)
    return np.array([scores[i] for i in range(len(scores))], dtype=np.float32)


def filter_captions(
    captions: List[str],
    question: Optional[str] = None,
    top_k: int = 5,
    redundancy_threshold: float = 0.8,
    relevance_weight: float = 0.3,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> List[str]:
    if not captions:
        return []

    cleaned = _dedupe_exact(captions)
    if len(cleaned) <= top_k:
        return cleaned

    model = SentenceTransformer(model_name)
    caption_embeddings = model.encode(cleaned, convert_to_tensor=True, normalize_embeddings=True)
    similarity = util.cos_sim(caption_embeddings, caption_embeddings).cpu().numpy()
    np.fill_diagonal(similarity, 0.0)

    scores = _textrank_scores(similarity)

    if question:
        question_embedding = model.encode(question, convert_to_tensor=True, normalize_embeddings=True)
        relevance = util.cos_sim(question_embedding, caption_embeddings).cpu().numpy().reshape(-1)
        scores = (1.0 - relevance_weight) * scores + relevance_weight * relevance

    ranked_indices = np.argsort(scores)[::-1]

    selected: List[int] = []
    for idx in ranked_indices:
        if len(selected) >= top_k:
            break
        if not selected:
            selected.append(idx)
            continue
        similarities_to_selected = similarity[idx, selected]
        if np.max(similarities_to_selected) < redundancy_threshold:
            selected.append(idx)

    return [cleaned[i] for i in selected]


def _load_json(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _save_json(path: str, data: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False)


def _load_pkl(path: str) -> Dict[str, List[str]]:
    with open(path, "rb") as handle:
        return pickle.load(handle)


def _save_pkl(path: str, data: Dict[str, List[str]]) -> None:
    with open(path, "wb") as handle:
        pickle.dump(data, handle)


def _load_question_map(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter captions with Sentence-BERT + TextRank")
    parser.add_argument("--input", required=True, help="Input captions (json list or pkl dict)")
    parser.add_argument("--output", required=True, help="Output captions (same format as input)")
    parser.add_argument(
        "--input-format",
        choices=["json", "pkl"],
        required=True,
        help="Input format: json for list, pkl for dict",
    )
    parser.add_argument("--question-map", help="Optional JSON mapping id->question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--redundancy-threshold", type=float, default=0.8)
    parser.add_argument("--relevance-weight", type=float, default=0.3)
    parser.add_argument(
        "--model-name",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence-BERT model name",
    )
    args = parser.parse_args()

    if args.input_format == "json":
        captions = _load_json(args.input)
        filtered = filter_captions(
            captions,
            question=None,
            top_k=args.top_k,
            redundancy_threshold=args.redundancy_threshold,
            relevance_weight=args.relevance_weight,
            model_name=args.model_name,
        )
        _save_json(args.output, filtered)
        return

    captions_map = _load_pkl(args.input)
    question_map = _load_question_map(args.question_map) if args.question_map else {}

    filtered_map: Dict[str, List[str]] = {}
    for key, captions in captions_map.items():
        filtered_map[key] = filter_captions(
            captions,
            question=question_map.get(str(key)),
            top_k=args.top_k,
            redundancy_threshold=args.redundancy_threshold,
            relevance_weight=args.relevance_weight,
            model_name=args.model_name,
        )

    _save_pkl(args.output, filtered_map)


if __name__ == "__main__":
    main()
