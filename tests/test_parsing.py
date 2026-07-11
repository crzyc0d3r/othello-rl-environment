from othello_env.parsing import extract_move, has_move_tag, has_think_tag, is_well_formatted


def test_extract_move_basic():
    text = "<think>d3 opens a strong line.</think><move>d3</move>"
    assert extract_move(text) == "d3"


def test_extract_move_is_case_and_whitespace_tolerant():
    text = "<THINK>reasoning</THINK>\n<MOVE>\n  F5  \n</MOVE>"
    assert extract_move(text) == "F5"


def test_extract_move_uses_last_tag_if_multiple():
    text = "<move>a1</move> actually wait <move>h8</move>"
    assert extract_move(text) == "h8"


def test_extract_move_returns_none_when_missing():
    assert extract_move("I think I'll play the corner.") is None
    assert extract_move("") is None


def test_has_tags():
    assert has_think_tag("<think>hi</think>")
    assert not has_think_tag("no tags here")
    assert has_move_tag("<move>d3</move>")
    assert not has_move_tag("no tags here")


def test_is_well_formatted_requires_think_before_move():
    good = "<think>reasoning</think><move>d3</move>"
    assert is_well_formatted(good)

    reversed_order = "<move>d3</move><think>reasoning</think>"
    assert not is_well_formatted(reversed_order)

    missing_think = "<move>d3</move>"
    assert not is_well_formatted(missing_think)

    missing_move = "<think>reasoning</think>"
    assert not is_well_formatted(missing_move)
