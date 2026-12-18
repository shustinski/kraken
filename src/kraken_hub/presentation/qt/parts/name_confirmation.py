"""manager_app: tolerant confirmation of a typed project or layer name."""
from __future__ import annotations

import unicodedata

# Zero-width characters carry no visible glyph but break byte-exact comparison.
_ZERO_WIDTH = ("\u200b", "\u200c", "\u200d", "\ufeff")

# Space-like characters that employees paste or type without seeing the change.
_EXTRA_SPACES = (
    "\u00a0",  # no-break space
    "\u1680",  # ogham space mark
    "\u2000",  # en quad
    "\u2001",  # em quad
    "\u2002",  # en space
    "\u2003",  # em space
    "\u2004",  # three-per-em space
    "\u2005",  # four-per-em space
    "\u2006",  # six-per-em space
    "\u2007",  # figure space
    "\u2008",  # punctuation space
    "\u2009",  # thin space
    "\u200a",  # hair space
    "\u202f",  # narrow no-break space
    "\u205f",  # medium mathematical space
    "\u3000",  # ideographic space
)


def _normalize(value: str) -> str:
    """Fold invisible and case-only differences while keeping the word intact."""
    result = unicodedata.normalize("NFC", value)
    for marker in _ZERO_WIDTH:
        result = result.replace(marker, "")
    for space in _EXTRA_SPACES:
        result = result.replace(space, " ")
    return result.strip().casefold()


def confirmation_matches(text: str, expected: str) -> bool:
    """Return True when *text* names the same project or layer as *expected*.

    Only invisible (zero-width, alternate space) and letter-case differences are
    tolerated; the typed value must still be the very same word.
    """
    name = _normalize(expected)
    return bool(name) and _normalize(text) == name
