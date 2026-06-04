from engine.fusion import reciprocal_rank_fusion


def test_rrf_rewards_agreement_across_retrievers():
    # "b" is ranked highly by both lists -> should win.
    dense = ["a", "b", "c"]
    sparse = ["b", "d", "a"]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    ids = [doc_id for doc_id, _ in fused]
    assert ids[0] == "b"


def test_rrf_is_scale_free_and_uses_rank_only():
    # Identical ranking from one retriever; scores depend only on rank, not
    # on any (absent) raw similarity/distance values.
    fused = dict(reciprocal_rank_fusion([["x", "y", "z"]], k=60))
    assert fused["x"] > fused["y"] > fused["z"]
    assert fused["x"] == 1.0 / (60 + 1)


def test_rrf_top_n_truncates():
    fused = reciprocal_rank_fusion([["a", "b", "c", "d"]], k=60, top_n=2)
    assert len(fused) == 2
    assert [d for d, _ in fused] == ["a", "b"]


def test_rrf_handles_empty_lists():
    assert reciprocal_rank_fusion([[], []]) == []
