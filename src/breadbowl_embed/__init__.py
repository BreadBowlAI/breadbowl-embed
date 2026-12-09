"""BreadBowl: encode once, retrieve and rerank."""
from ._version import __version__
from .chunking import Chunk, ChunkingConfig, chunk_text
from .config import ScoringConfig
from .embeddings import Embeddings, Encoding
from .families import ModelFamily, UnknownArchitectureError, register_family
from .filters import Filter, FilterError
from .model import BreadBowl, BreadBowlTokenizer, set_release_metadata
from .representation import Dimensions, Representation
from .retrieval import Index, SearchProfile, SearchResult
from .scoring import Explanation, Scores, explain, score, score_routing
from .tokenization import TokenizedText

__all__ = ["BreadBowl", "BreadBowlTokenizer", "Chunk", "ChunkingConfig", "Dimensions", "Embeddings", "Encoding",
           "Explanation", "Filter", "FilterError", "Index", "ModelFamily", "Representation", "ScoringConfig",
           "Scores", "SearchProfile", "SearchResult", "TokenizedText", "UnknownArchitectureError", "chunk_text",
           "explain", "register_family", "score", "score_routing", "set_release_metadata", "__version__"]
