"""Unit tests for the tolerant name-confirmation helper.

The desktop deletion dialogs ask the employee to retype a project or layer
name. The comparison used to be byte-exact, so an invisible difference (a
stray space, a non-breaking space, a zero-width character, a different keyboard
layout case) made a correct name look wrong. These tests pin the tolerant
normalization while keeping genuinely different names rejected.
"""
from __future__ import annotations

import pytest

from kraken_hub.presentation.qt.parts.name_confirmation import confirmation_matches


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        # Identical text always matches.
        ("Atmega", "Atmega"),
        # Leading / trailing whitespace is tolerated.
        ("  Atmega", "Atmega"),
        ("Atmega  ", "Atmega"),
        ("\tAtmega\n", "Atmega"),
        # Non-breaking and thin spaces count as regular spaces.
        ("Atmega\u00a0", "Atmega"),
        ("\u00a0Atmega", "Atmega"),
        ("At\u2009mega", "At mega"),
        ("Metal\u202f1", "Metal 1"),
        # Zero-width characters are invisible and ignored.
        ("At\u200bmega", "Atmega"),
        ("Atmega\u200d", "Atmega"),
        ("\ufeffAtmega", "Atmega"),
        ("At\u200c\u200dmega", "Atmega"),
        # Case differences for both Latin and Cyrillic names.
        ("METAL", "metal"),
        ("metal", "METAL"),
        ("\u041c\u0415\u0422\u0410\u041b\u041b", "\u043c\u0435\u0442\u0430\u043b\u043b"),
        # A combination of invisible differences at once.
        ("\u200bAtmega\u00a0", "Atmega"),
    ],
)
def test_confirmation_matches_tolerates_invisible_differences(
    typed: str, expected: str
) -> None:
    assert confirmation_matches(typed, expected) is True


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        # Genuinely different names must stay rejected.
        ("Atmega2", "Atmega"),
        ("Metal 2", "Metal ²"),
        ("", "\u200b"),
        ("Atmem", "Atmega"),
        ("", "Atmega"),
        ("   ", "Atmega"),
        ("\u00a0\u200b", "Atmega"),
        ("Atmega X", "Atmega"),
        ("\u043c\u0435\u0442\u0430\u043b\u043b", "\u0434\u0435\u0440\u0435\u0432\u043e"),
    ],
)
def test_confirmation_matches_rejects_different_names(typed: str, expected: str) -> None:
    assert confirmation_matches(typed, expected) is False
