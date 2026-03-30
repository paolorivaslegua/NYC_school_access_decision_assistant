import unittest
from unittest import mock

from src.embeddings import embed_texts


class EmbeddingTests(unittest.TestCase):
    @mock.patch("src.embeddings._local_embedding_function")
    @mock.patch("src.embeddings.config.get_embedding_provider", return_value="local")
    def test_embed_texts_uses_local_provider(self, _mock_provider, mock_local_function):
        local_function = mock.Mock(return_value=[[0.1, 0.2], [0.3, 0.4]])
        mock_local_function.return_value = local_function
        embeddings = embed_texts(["first", "second"])
        self.assertEqual(embeddings, [[0.1, 0.2], [0.3, 0.4]])
        local_function.assert_called_once_with(["first", "second"])

    @mock.patch("src.embeddings.config.get_embedding_provider", return_value="none")
    def test_embed_texts_raises_when_embeddings_disabled(self, _mock_provider):
        with self.assertRaises(RuntimeError):
            embed_texts(["hello"])


if __name__ == "__main__":
    unittest.main()
