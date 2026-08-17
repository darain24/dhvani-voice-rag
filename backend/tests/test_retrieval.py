from pathlib import Path

from app.retrieval import HybridRetriever, load_corpus


def test_language_aware_retrieval_returns_hindi_first():
    corpus = Path(__file__).resolve().parents[1] / "data" / "sample_corpus.jsonl"
    retriever = HybridRetriever(load_corpus(corpus))
    results = retriever.search("प्रकाश संश्लेषण क्या है?", "hi")
    assert results[0].language == "hi"
    assert results[0].source_passage_id == "101"
