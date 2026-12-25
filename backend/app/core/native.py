"""Load PyTorch's native libraries before anything else (Windows).

On Windows, loading PyTorch after NumPy/pandas fails with
"[WinError 1114] ... c10.dll", and loading it for the first time from a worker
thread can crash the process. This module is imported first by the app and by
the evaluation runner, so PyTorch (used for embeddings by ChromaDB and
LlamaIndex) is loaded on the main thread before NumPy. Skipped under pytest,
where embeddings are not used.
"""

import logging
import sys

logger = logging.getLogger(__name__)
EMBEDDINGS_AVAILABLE = False

if "pytest" not in sys.modules:
    try:
        import torch  # noqa: F401
        import sentence_transformers  # noqa: F401

        EMBEDDINGS_AVAILABLE = True
    except Exception as exc:  # embeddings then fall back to lexical scoring
        logger.warning("Embedding libraries unavailable: %s: %s", type(exc).__name__, exc)
