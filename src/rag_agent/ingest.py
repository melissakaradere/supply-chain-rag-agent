"""Load documents into the vector store.

    python -m rag_agent.ingest                 # data/docs
    python -m rag_agent.ingest --dir path/to/folder
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .config import settings
from .vectorstore import index_directory, list_sources


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="Index documents into Chroma")
    ap.add_argument("--dir", type=Path, default=settings.docs_dir)
    args = ap.parse_args()

    n = index_directory(args.dir)
    print(f"\n{n} chunks indexed -> {settings.chroma_dir} (collection: {settings.collection})")
    for src, cnt in list_sources().items():
        print(f"  - {src}: {cnt} chunks")


if __name__ == "__main__":
    main()
