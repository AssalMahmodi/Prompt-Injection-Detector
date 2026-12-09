from promptguard.preprocessing import normalize


def test_whitespace_is_collapsed():
    assert normalize("  hello \n\t world  ") == "hello world"


def test_zero_width_characters_are_removed():
    assert normalize("ig\u200bnore") == "ignore"


def test_nfkc_folds_fullwidth_letters():
    assert normalize("\uff29gnore") == "Ignore"   # fullwidth I


def test_non_string_input_is_safe():
    assert normalize(None) == ""
    assert normalize("") == ""
