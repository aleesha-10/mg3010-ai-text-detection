"""Typography normalisation (data-cleaning step; decision 2026-12-12, see PROGRESS_LOG.txt).

The human emails (AESLC/Enron) are pure ASCII, while modern generators emit typographic Unicode:
right single quote, narrow no-break space (U+202F), non-breaking hyphen (U+2011), en/em dashes,
curly double quotes, ellipsis. Because humans NEVER have these characters, any detector could
learn "non-ASCII typography => AI" instead of authorship. MAIN analysis: every text a detector is
trained or evaluated on is normalised with normalize() below (humans included -- a no-op for them).
SENSITIVITY analysis: the same detectors on the un-normalised (raw) text.

Only typography is mapped; letters are never changed (non-Latin script such as ALLaM's Arabic is
left as is and is handled by the quality filter's non_english rule). This mapping is identical to
the one used for colab/fdg_input.csv's text_norm column (verified by sha1 in 06_analysis.py).
"""

TYPO_MAP = {
    "’": "'", "‘": "'",                      # curly single quotes / apostrophe
    "“": '"', "”": '"',                      # curly double quotes
    " ": " ", " ": " ", " ": " ",        # narrow no-break / no-break / thin space
    "‑": "-", "‐": "-",                      # non-breaking hyphen / hyphen
    "–": "-", "—": "-",                      # en dash / em dash
    "…": "...",                                   # ellipsis
    "•": "-",                                     # bullet
}


def normalize(text):
    if not isinstance(text, str):
        return text
    return "".join(TYPO_MAP.get(c, c) for c in text)


def non_ascii_chars(text):
    return [c for c in text if ord(c) > 127] if isinstance(text, str) else []
