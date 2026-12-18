from src.fusion import reciprocal_rank_fusion


def test_doc_ranked_by_both_retrievers_wins():
    fused = reciprocal_rank_fusion({"dense": ["a", "b", "c"], "bm25": ["c", "d", "a"]}, k=60)
    ids = [doc_id for doc_id, _, _ in fused]
    # a: 1/61 + 1/63, c: 1/63 + 1/61 -> tie, broken by id; both beat single-list docs
    assert ids[:2] == ["a", "c"]
    assert set(ids[2:]) == {"b", "d"}


def test_scores_and_ranks_are_correct():
    fused = dict((d, (s, r)) for d, s, r in reciprocal_rank_fusion({"x": ["a", "b"], "y": ["b"]}, k=10))
    assert abs(fused["b"][0] - (1 / 12 + 1 / 11)) < 1e-12
    assert fused["b"][1] == {"x": 2, "y": 1}
    assert fused["a"][1] == {"x": 1}


def test_weights_shift_the_ranking():
    lists = {"dense": ["a"], "bm25": ["b"]}
    assert reciprocal_rank_fusion(lists, weights={"bm25": 2.0})[0][0] == "b"
    assert reciprocal_rank_fusion(lists, weights={"dense": 2.0})[0][0] == "a"


def test_duplicates_within_a_list_count_once():
    fused = reciprocal_rank_fusion({"x": ["a", "a", "b"]}, k=0)
    assert fused[0] == ("a", 1.0, {"x": 1})


def test_empty_input():
    assert reciprocal_rank_fusion({}) == []
