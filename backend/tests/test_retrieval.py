from pathlib import Path

from app.retrieval import HybridRetriever, load_corpus


def test_language_aware_retrieval_returns_hindi_first():
    corpus = Path(__file__).resolve().parents[1] / "data" / "sample_corpus.jsonl"
    retriever = HybridRetriever(load_corpus(corpus), use_ml=False)
    results = retriever.search("प्रकाश संश्लेषण क्या है?", "hi")
    assert results[0].language == "hi"
    assert results[0].source_passage_id == "101"


def test_language_partition_excludes_unrelated_languages_from_primary_results():
    corpus = Path(__file__).resolve().parents[1] / "data" / "sample_corpus.jsonl"
    retriever = HybridRetriever(load_corpus(corpus), use_ml=False)
    results = retriever.search("ஒளிச்சேர்க்கை என்றால் என்ன?", "ta")
    assert results[0].language == "ta"
    assert all(result.language in {"ta", "en"} for result in results)


def test_repeated_voice_query_cache_ignores_punctuation():
    corpus = Path(__file__).resolve().parents[1] / "data" / "sample_corpus.jsonl"
    retriever = HybridRetriever(load_corpus(corpus), use_ml=False)

    first = retriever.search("What is photosynthesis?", "en")
    second = retriever.search("  what is photosynthesis  ", "en")

    assert [chunk.id for chunk in first] == [chunk.id for chunk in second]
    assert len(retriever._search_cache) == 1
