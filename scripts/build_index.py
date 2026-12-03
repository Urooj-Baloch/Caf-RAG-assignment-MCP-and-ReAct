"""
Build both ChromaDB collections (baseline + chunked). No PYTHONPATH needed.

    python scripts/build_index.py

The first run downloads the E5 embedding model (~470 MB).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common  # noqa: F401  (puts src/ on sys.path)

from server.indexer import main

if __name__ == "__main__":
    main()
