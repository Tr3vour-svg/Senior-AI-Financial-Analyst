"""Step 2: semantic chunking by section title, preserving tables."""
from __future__ import annotations

import copy
import logging
from typing import List, Sequence

log = logging.getLogger(__name__)

MAX_CHARACTERS = 4000           # hard upper limit per chunk
NEW_AFTER_N_CHARS = 3200        # soft target for "full" chunks
COMBINE_UNDER_N_CHARS = 1200    # merge small neighbouring sections
OVERLAP = 300                   # overlap between chunks for coherence
TINY_CHUNK_CHARS = 150          # chunks shorter than this get merged


def merge_tiny_chunks(chunks: Sequence, tiny: int = TINY_CHUNK_CHARS) -> List:
    """Merge very short non-table chunks into the chunk that follows them."""
    from unstructured.documents.elements import CompositeElement, Table

    merged: List = []
    skip_next = False
    for i, chunk in enumerate(chunks):
        if skip_next:
            skip_next = False
            continue
        if len(str(chunk)) < tiny and i < len(chunks) - 1 and not isinstance(chunk, Table):
            nxt = chunks[i + 1]
            combined = CompositeElement(text=f"{chunk}\n\n{nxt}")
            combined.metadata = copy.deepcopy(chunk.metadata)
            if hasattr(nxt, "metadata"):
                combined.metadata.__dict__.update(nxt.metadata.__dict__)
            merged.append(combined)
            skip_next = True
        else:
            merged.append(chunk)
    return merged


def create_chunks(elements: Sequence) -> List:
    """Chunk raw elements by title, then clean up tiny fragments."""
    from unstructured.chunking.title import chunk_by_title
    from unstructured.documents.elements import Table

    chunks = chunk_by_title(
        list(elements),
        max_characters=MAX_CHARACTERS,
        new_after_n_chars=NEW_AFTER_N_CHARS,
        combine_text_under_n_chars=COMBINE_UNDER_N_CHARS,
        overlap=OVERLAP,
    )
    merged = merge_tiny_chunks(chunks)
    lengths = [len(str(c)) for c in merged] or [0]
    log.info(
        "Chunks: %d (initial %d) | avg %d chars, min %d, max %d | tables %d",
        len(merged), len(chunks), sum(lengths) // len(lengths), min(lengths), max(lengths),
        sum(isinstance(c, Table) for c in merged),
    )
    return merged
