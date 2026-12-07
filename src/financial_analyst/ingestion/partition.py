"""Step 1: layout-aware PDF partitioning with per-file caching."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List

log = logging.getLogger(__name__)


def find_pdfs(pdf_dir: Path) -> List[Path]:
    """All PDFs in ``pdf_dir``, sorted by name."""
    return sorted(Path(pdf_dir).glob("*.pdf"))


def partition_pdf_file(path: Path):
    """Partition one PDF into layout elements using the hi-res vision model."""
    from unstructured.partition.pdf import partition_pdf

    elements = partition_pdf(
        filename=str(path),
        strategy="hi_res",               # model-based layout detection
        infer_table_structure=True,      # critical for 10-K financial tables
        extract_image_block_types=["Image"],
        extract_image_block_to_payload=False,  # keeps the cache small
        chunking_strategy=None,          # chunking is a separate step
    )
    for element in elements:
        element.metadata.filename = path.name
    return elements


def partition_all(pdf_paths: Iterable[Path], cache_dir: Path, force: bool = False) -> list:
    """Partition every PDF, caching each one as JSON so a crash can resume.

    The notebook kept one big pickle on Google Drive. One JSON file per PDF is
    safer (no pickle) and means only the unfinished files are redone.
    """
    from unstructured.staging.base import elements_from_json, elements_to_json

    cache_dir = Path(cache_dir) / "elements"
    cache_dir.mkdir(parents=True, exist_ok=True)

    all_elements: list = []
    for path in pdf_paths:
        cache_file = cache_dir / f"{path.stem}.json"
        if cache_file.exists() and not force:
            log.info("Using cached elements for %s", path.name)
            elements = elements_from_json(filename=str(cache_file))
        else:
            log.info("Partitioning %s (this is slow)...", path.name)
            try:
                elements = partition_pdf_file(path)
            except Exception:
                log.exception("Failed to partition %s; skipping", path.name)
                continue
            elements_to_json(elements, filename=str(cache_file))
            log.info("Extracted %d elements from %s", len(elements), path.name)
        # elements_from_json does not restore the filename on every version
        for element in elements:
            if not getattr(element.metadata, "filename", None):
                element.metadata.filename = path.name
        all_elements.extend(elements)
    return all_elements
