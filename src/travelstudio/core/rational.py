"""Exact frame-rate and time arithmetic. Editorial time is never a float."""
from __future__ import annotations

from fractions import Fraction

# Decimal spellings of NTSC rates -> exact rationals.
_NTSC = {
    Fraction(2997, 100): Fraction(30000, 1001),
    Fraction(23976, 1000): Fraction(24000, 1001),
    Fraction(5994, 100): Fraction(60000, 1001),
    Fraction(11988, 100): Fraction(120000, 1001),
    Fraction(14985, 1000): Fraction(15000, 1001),
    Fraction(47952, 1000): Fraction(48000, 1001),
}


def parse_rate(value: str | int | float | Fraction) -> Fraction:
    """Parse '30000/1001', '25', '29.97', 29.97002997 or a Fraction into an exact rate."""
    try:
        if isinstance(value, Fraction):
            rate = value
        elif isinstance(value, bool):
            raise ValueError("bool is not a rate")
        elif isinstance(value, int):
            rate = Fraction(value)
        elif isinstance(value, float):
            rate = Fraction(str(round(value, 3)))
        else:
            text = str(value).strip()
            if "/" in text:
                num, den = text.split("/", 1)
                if int(den) == 0:
                    raise ValueError(f"zero denominator in rate {value!r}")
                rate = Fraction(int(num), int(den))
            else:
                rate = Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid rate {value!r}: {exc}") from exc
    if rate <= 0:
        raise ValueError(f"non-positive rate {value!r}")
    return _NTSC.get(rate, rate)


def fmt_rational(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def frames_to_seconds(frames: int, rate: Fraction) -> Fraction:
    return Fraction(frames) / rate


def seconds_to_frames(seconds: Fraction | float | int, rate: Fraction) -> int:
    """Nearest frame index; exact halves round away from zero."""
    x = Fraction(seconds) * rate
    if x >= 0:
        return int(x + Fraction(1, 2))
    return -int(-x + Fraction(1, 2))


def parse_seconds(value: str | int | float | Fraction, *, signed: bool = False) -> Fraction:
    """Parse a non-negative exact time in seconds: 'num/den', an int, a Fraction or a decimal string ('66.25').
    Floats are taken at microsecond precision (they come from probes/pts); editorial time stays exact after this."""
    try:
        if isinstance(value, bool):
            raise ValueError("bool is not a time")
        if isinstance(value, Fraction):
            t = value
        elif isinstance(value, int):
            t = Fraction(value)
        elif isinstance(value, float):
            t = Fraction(str(round(value, 6)))
        else:
            text = str(value).strip()
            if "/" in text:
                num, den = text.split("/", 1)
                t = Fraction(int(num), int(den))
            else:
                t = Fraction(text)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid time {value!r}: {exc}") from exc
    if t < 0 and not signed:
        raise ValueError(f"negative time {value!r}")
    return t


def parse_offset_seconds(value: str | int | float | Fraction) -> Fraction:
    """Like parse_seconds, but signed (offsets between clocks)."""
    return parse_seconds(value, signed=True)
