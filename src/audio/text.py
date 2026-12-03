"""Normalización de texto y vocabulario de caracteres para CTC."""
from __future__ import annotations

import re

from src.common import DIGIT_WORDS

BLANK = "_"  # índice 0 reservado para el símbolo 'blank' de CTC
VOCAB = [BLANK, " ", "'"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
CHAR2IDX = {c: i for i, c in enumerate(VOCAB)}


def normalize(text: str) -> str:
    """Minúsculas, dígitos -> palabras, solo [a-z' ], espacios simples."""
    text = text.lower()
    text = re.sub(r"\d", lambda m: f" {DIGIT_WORDS[int(m.group())]} ", text)
    text = re.sub(r"[^a-z' ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def encode(text: str) -> list[int]:
    return [CHAR2IDX[c] for c in normalize(text)]


def greedy_decode(ids) -> str:
    """Decodificación voraz de CTC: colapsa repeticiones y elimina blanks."""
    out, prev = [], None
    for i in ids:
        i = int(i)
        if i != prev and i != 0:
            out.append(VOCAB[i])
        prev = i
    return re.sub(r"\s+", " ", "".join(out)).strip()


def words_to_digits(text: str) -> str:
    """'three one four' -> '314' (palabras no reconocidas se marcan con '?')."""
    m = {w: str(i) for i, w in enumerate(DIGIT_WORDS)}
    return "".join(m.get(w, "?") for w in text.split())
