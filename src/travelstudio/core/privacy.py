"""Shared private-metadata key pattern. Over-matching is acceptable: fail closed."""
import re

PRIVATE_KEY = re.compile(
    r"gps|location|latitude|longitude|altitude|iso6709|city|country|province|state|sublocation|region|place", re.I)
