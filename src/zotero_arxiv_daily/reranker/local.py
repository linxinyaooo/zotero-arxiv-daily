from functools import cached_property
import logging
import warnings

import numpy as np

from .base import BaseReranker, register_reranker


@register_reranker("local")
class LocalReranker(BaseReranker):
    # One reranker per executor, with fixed model and encoding options.
    _corpus_cache = None

    @cached_property
    def _encoder(self):
        from sentence_transformers import SentenceTransformer
        if not self.config.executor.debug:
            from transformers.utils import logging as transformers_logging
            from huggingface_hub.utils import logging as hf_logging

            transformers_logging.set_verbosity_error()
            hf_logging.set_verbosity_error()
            logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
            logging.getLogger("sentence_transformers.SentenceTransformer").setLevel(logging.ERROR)
            logging.getLogger("transformers").setLevel(logging.ERROR)
            logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
            logging.getLogger("huggingface_hub.utils._http").setLevel(logging.ERROR)
            warnings.filterwarnings("ignore", category=FutureWarning)

        print("Loading local embedding model", flush=True)
        return SentenceTransformer(self.config.reranker.local.model, trust_remote_code=True)

    def get_similarity_score(self, s1: list[str], s2: list[str]) -> np.ndarray:
        encoder = self._encoder
        kwargs = dict(self.config.reranker.local.encode_kwargs or {})
        kwargs["show_progress_bar"] = True
        print(f"Encoding {len(s1)} candidates", flush=True)
        candidates = encoder.encode(s1, **kwargs)

        # Keep only the latest corpus. Column order matters for time decay.
        key = tuple(s2)
        if self._corpus_cache is None or self._corpus_cache[0] != key:
            print(f"Encoding {len(s2)} Zotero abstracts", flush=True)
            corpus = encoder.encode(s2, **kwargs)
            self._corpus_cache = (key, corpus)
        else:
            print(f"Reusing {len(s2)} Zotero embeddings", flush=True)
            corpus = self._corpus_cache[1]
        return encoder.similarity(candidates, corpus).numpy()
