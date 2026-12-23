from fractions import Fraction

import pytest

from travelstudio.core.rational import fmt_rational, frames_to_seconds, parse_rate, seconds_to_frames

NTSC30 = Fraction(30000, 1001)


@pytest.mark.parametrize("raw,expected", [
    ("30000/1001", NTSC30),
    ("25", Fraction(25)),
    ("25/1", Fraction(25)),
    ("29.97", NTSC30),
    (29.97002997003, NTSC30),
    ("600/19", Fraction(600, 19)),
    ("24000/1001", Fraction(24000, 1001)),
    ("23.976", Fraction(24000, 1001)),
    (120, Fraction(120)),
    ("59.94", Fraction(60000, 1001)),
    (119.88, Fraction(120000, 1001)),
    ("29.976", Fraction(3747, 125)),
    (Fraction(25), Fraction(25)),
    ("14.985", Fraction(15000, 1001)),
    ("47.952", Fraction(48000, 1001)),
])
def test_parse_rate(raw, expected):
    assert parse_rate(raw) == expected


@pytest.mark.parametrize("bad", ["0/0", "30/0", "0", "-25", "abc", True])
def test_parse_rate_rejects(bad):
    with pytest.raises(ValueError):
        parse_rate(bad)


def test_frames_seconds_roundtrip():
    assert frames_to_seconds(300, NTSC30) == Fraction(1001, 100)
    assert seconds_to_frames(Fraction(1001, 100), NTSC30) == 300
    assert seconds_to_frames(0.5, Fraction(25)) == 13  # 12.5 rounds half up


def test_fmt_rational():
    assert fmt_rational(NTSC30) == "30000/1001"
    assert fmt_rational(Fraction(25)) == "25/1"
