"""Exercise local ranking without downloading a model or contacting any service."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

try:
    import numpy as np
except ImportError:
    np = None


class EmbeddingCacheTests(unittest.TestCase):
    def setUp(self):
        self.factory = Mock()
        self.encoder = self.factory.return_value
        self.encoder.encode.side_effect = lambda texts, **kwargs: tuple(texts)
        modules = {name: Mock() for name in ("omegaconf", "openai", "tiktoken", "loguru")}
        modules["sentence_transformers"] = NS(SentenceTransformer=self.factory)
        if np is None:
            modules["numpy"] = Mock()
        self.enterContext(patch.dict(sys.modules, modules))
        from zotero_arxiv_daily.reranker.local import LocalReranker
        self.config = NS(executor=NS(debug=True),
                         reranker=NS(local=NS(model="fake", encode_kwargs={"batch_size": 4})))
        self.ranker = LocalReranker(self.config)

    def test_cache_key_and_instance_lifetime(self):
        corpus = ["a", "b"]
        for candidate in ("day1", "day2"):
            self.ranker.get_similarity_score([candidate], list(corpus))
        corpus.reverse()
        self.ranker.get_similarity_score(["day3"], list(corpus))
        self.ranker.get_similarity_score(["day4"], ["b", "c"])
        self.factory.assert_called_once_with("fake", trust_remote_code=True)
        self.assertEqual([c.args[0] for c in self.encoder.encode.call_args_list],
                         [["day1"], ["a", "b"], ["day2"], ["day3"], ["b", "a"], ["day4"], ["b", "c"]])
        self.assertEqual(self.encoder.similarity.call_args_list[1].args, (("day2",), ("a", "b")))
        type(self.ranker)(self.config).get_similarity_score(["new"], ["b", "c"])
        self.assertEqual(self.factory.call_count, 2)
        self.assertEqual(self.encoder.encode.call_count, 9)

    def test_retry_after_corpus_failure(self):
        self.encoder.encode.side_effect = [1, RuntimeError(), 2, 3]
        with self.assertRaises(RuntimeError):
            self.ranker.get_similarity_score(["x"], ["a"])
        self.ranker.get_similarity_score(["y"], ["a"])
        self.encoder.similarity.assert_called_once_with(2, 3)
        self.factory.assert_called_once()

    @unittest.skipIf(np is None, "ranking arithmetic requires NumPy")
    def test_cached_ranking_matches_fresh_ranking(self):
        def similarity(left, right):
            return NS(numpy=lambda: np.equal.outer(left, right).astype(float))
        self.encoder.similarity.side_effect = similarity
        corpus = [NS(abstract="old", added_date=1), NS(abstract="new", added_date=2)]
        def scores(ranker):
            papers = [NS(abstract=x) for x in ("old", "new")]
            return [(p.abstract, p.score) for p in ranker.rerank(papers, corpus)]
        self.ranker.rerank([NS(abstract="yesterday")], corpus)
        cached = scores(self.ranker)
        self.assertEqual(cached, scores(type(self.ranker)(self.config)))
        self.assertEqual(cached[0][0], "new")
