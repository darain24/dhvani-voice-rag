from app.chunking import Passage, chunk_passages, fixed_size


def test_all_four_strategies_preserve_metadata():
    passages = [Passage("p1", "One sentence. Another related sentence.", "hi", True)]
    for strategy in ("fixed", "semantic", "native", "metadata"):
        chunks = chunk_passages(passages, strategy)
        assert chunks
        assert chunks[0].language == "hi"
        assert chunks[0].source_passage_id == "p1"


def test_fixed_overlap_does_not_loop():
    chunks = fixed_size(
        [Passage("p", " ".join(str(i) for i in range(20)), "en")], size=8, overlap=2
    )
    assert len(chunks) == 3
