import math
from collections import Counter, defaultdict
from pathlib import Path

from .indexer import DEFAULT_INDEX_PATH, load_index
from .models import Chunk, MinimalSource
from .tokenizer import tokenize


class BM25Retriever:
    def __init__(
        self,
        documents: list[Chunk],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and b between 0 and 1")
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.document_tokens: list[Counter[str]] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.document_frequency: Counter[str] = Counter()
        for document_id, document in enumerate(documents):
            terms = tokenize(document.text) + tokenize(document.file_path)
            frequencies = Counter(terms)
            self.document_tokens.append(frequencies)
            for term, frequency in frequencies.items():
                self.postings[term].append((document_id, frequency))
                self.document_frequency[term] += 1
        self.document_lengths = [
            sum(counts.values()) for counts in self.document_tokens
        ]
        self.average_length = (
            sum(self.document_lengths) / len(self.document_lengths)
            if self.document_lengths
            else 0.0
        )

    @classmethod
    def from_index(
        cls,
        index_path: str | Path = DEFAULT_INDEX_PATH,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> "BM25Retriever":
        return cls(load_index(index_path), k1=k1, b=b)

    def _rank(self, query: str, k: int) -> list[Chunk]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if k < 1:
            raise ValueError("k must be at least 1")
        scores: dict[int, float] = defaultdict(float)
        query_terms = set(tokenize(query))
        document_count = len(self.documents)
        if not document_count:
            return []
        for term in query_terms:
            term_postings = self.postings.get(term, [])
            frequency = self.document_frequency.get(term, 0)
            inverse_document_frequency = math.log(
                1.0 + (document_count - frequency + 0.5) / (frequency + 0.5)
            )
            for document_id, term_frequency in term_postings:
                length = self.document_lengths[document_id]
                denominator = term_frequency + self.k1 * (
                    1 - self.b + self.b * length / (self.average_length or 1.0)
                )
                scores[document_id] += inverse_document_frequency * (
                    term_frequency * (self.k1 + 1) / denominator
                )
        ranked_ids = sorted(scores, key=lambda item: scores[item], reverse=True)[:k]
        return [self.documents[document_id] for document_id in ranked_ids]

    def search(self, query: str, k: int = 5) -> list[MinimalSource]:
        return [
            MinimalSource(
                file_path=document.file_path,
                first_character_index=document.first_character_index,
                last_character_index=document.last_character_index,
            )
            for document in self._rank(query, k)
        ]

    def retrieve(self, query: str, k: int = 5) -> list[Chunk]:
        return self._rank(query, k)
