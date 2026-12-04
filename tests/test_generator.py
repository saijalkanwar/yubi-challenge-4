from src.constants import CALL_WINDOW_END_HOUR, CALL_WINDOW_START_HOUR, OUTSIDE_HOURS
from src.generator.generate import generate_calls, luhn_check_digit
from src.generator.templates import HELDOUT, TRAIN


def test_deterministic_for_same_seed():
    assert list(generate_calls(200, seed=7)) == list(generate_calls(200, seed=7))


def test_different_seed_differs():
    assert list(generate_calls(50, seed=1)) != list(generate_calls(50, seed=2))


def test_unique_call_ids():
    ids = [c["call_id"] for c in generate_calls(2000, seed=1)]
    assert len(ids) == len(set(ids))


def test_hour_label_matches_time():
    for c in generate_calls(2000, seed=3):
        hour = int(c["start_local_time"][:2])
        outside = not (CALL_WINDOW_START_HOUR <= hour < CALL_WINDOW_END_HOUR)
        assert outside == (OUTSIDE_HOURS in c["violations"])


def test_luhn_known_value():
    assert luhn_check_digit("7992739871") == "3"


def test_turns_alternate_and_are_nonempty():
    for split in ("train", "heldout"):
        for c in generate_calls(500, seed=5, split=split):
            for i, turn in enumerate(c["turns"]):
                assert turn["speaker"] == ("agent" if i % 2 == 0 else "customer")
                assert turn["text"].strip()


def test_template_splits_have_same_keys():
    assert set(TRAIN) == set(HELDOUT)