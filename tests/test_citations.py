from src.citations import NOT_FOUND_MESSAGE, citation_coverage, extract_citation_numbers, is_abstention


def test_extract_citation_numbers_keeps_first_seen_order():
    answer = "Revenue was $4,812.5 million [2]. Margin was 21.2% [1, 2]. EPS was $3.91 [3][1]."
    assert extract_citation_numbers(answer) == [2, 1, 3]


def test_dollar_amounts_are_not_citations():
    assert extract_citation_numbers("Revenue of $4,812.5 million (see note 7).") == []


def test_abstention_detection():
    assert is_abstention(NOT_FOUND_MESSAGE)
    assert is_abstention("I could not find this information in the provided documents")
    assert not is_abstention("Revenue was $4,812.5 million [1].")


def test_citation_coverage():
    answer = "Revenue grew to $4,812.5 million in 2024 [1]. Margins expanded meaningfully across segments."
    assert citation_coverage(answer) == 0.5
    assert citation_coverage(NOT_FOUND_MESSAGE) == 1.0
    assert citation_coverage("- Revenue: $4,812.5 million in fiscal 2024 [1]\n- EPS: $3.91 per diluted share [3]") == 1.0
