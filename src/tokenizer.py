import re


_IDENTIFIER_RE = re.compile(r"[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


def tokenize(text: str) -> list[str]:
    """Return normalized words while retaining complete code identifiers."""
    tokens: list[str] = []
    for identifier in _IDENTIFIER_RE.findall(text):
        normalized = identifier.lower()
        tokens.append(normalized)

        camel_parts = _CAMEL_BOUNDARY_RE.sub(" ", identifier).split()
        for part in camel_parts:
            tokens.extend(
                subtoken.lower() for subtoken in re.split(r"[_-]+", part) if subtoken
            )
    return tokens
