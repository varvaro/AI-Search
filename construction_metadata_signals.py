"""PR9.8.4 — pure filename/path signals shared by the classifier and extraction.

Metadata only: a filename and a relative path go in, booleans come out. No
database, no model, no network, no LLM, no chunk body, no chunk heading. Every
function here is O(len(input)) and importing this module pulls in nothing but
`re` and `unicodedata`, which is what lets both the ranking-path document
classifier and the identity extraction layer depend on it without either one
depending on the other.

Why this module exists at all: the bounded UNKNOWN -> DRAWING classifier rule
added in PR9.8.4 needs the same drawing-type / structural-element / floor
surfaces that identity extraction already recognises. Two independent copies of
those surfaces would silently drift apart, and the classifier is on the ranking
path, so drift would change search results. The surfaces are therefore declared
once, here, and tests/test_document_classifier_v2_pr984.py asserts that this
declaration and the extraction layer's own map stay byte-identical.

Surface lists are explicit attested spellings, never prefix or suffix matching.
Measured over all 6380 production filenames, a "token startswith seed" rule
turns "zakladni" (basic) into "základ" (foundation), "betonpumpa" into "beton",
and "rezaa"/"rezbb" (sheet lettering) into "řez".

NFC composition before folding is mandatory: 2785 of 6380 production document
names are stored NFD-decomposed by macOS, so "Půdorys" is P + u + U+030A +
dorys and tokenizing before composing loses the term entirely.
"""
from __future__ import annotations

import re
import unicodedata

# Attested drawing-type filename spellings, diacritics-folded. Corpus counts
# (filename tokens over 6380 documents): tvar 25, rez 22, řez 8, řezy 15,
# rezy 4, půdorys 48, pudorys 9, půdorysy 3, detail 23, detaily 5, schéma 17,
# schema 11.
DRAWING_TYPE_SURFACES = frozenset({
    "tvar",
    "rez", "rezy",
    "pudorys", "pudorysy",
    "detail", "detaily",
    "schema", "schemata",
})

# Attested structural-element filename spellings, diacritics-folded. Corpus
# counts: stropu 12, strop 1, sten 18, stena 1, sloupu 42, sloupy 2, vyztuz 47,
# vyztuze 5, zakladu 6, patky 7. The bare "zaklad" is deliberately absent: it
# means *basis* as often as *foundation* in Czech ("00_Základ dokumentace
# BOZP"), so only the unambiguous inflected forms are listed.
STRUCTURAL_ELEMENT_SURFACES = frozenset({
    "strop", "stropu",
    "stena", "sten",
    "sloupu", "sloupy",
    "vyztuz", "vyztuze",
    "zakladu",
    "patky",
})

# Czech design-stage codes that mark a production or as-built drawing package:
# VTD = výrobní technická dokumentace, DSPS = dokumentace skutečného provedení
# stavby. Boundary-anchored because "vtd" and "dsps" are short enough to occur
# inside unrelated tokens.
_STAGE_CODE = re.compile(r"(?<![a-z0-9])(?:vtd|dsps)(?![a-z0-9])")

# Administrative nouns. A filename carrying one of these describes a document
# *about* construction work rather than a drawing of it, however many drawing
# words it also contains: "ND Smíchov_ZSJ_VTD_01_Technická zpráva" and
# "ND Smíchov_ZSJ_VTD_09_STATICKÝ VÝPOČET" both sit inside a drawing package.
# Stems are declension-tolerant; only the "tz" abbreviation is boundary-anchored,
# because as a substring it fires on ordinary words.
_ADMINISTRATIVE_NOUN = re.compile(
    r"zprav|protokol|posudek|vypocet|nabidk|rozpocet|smlouv|zapis|prohlaseni|"
    r"certifik|atest|technicky\s+list|katalog|manual|navod|"
    r"(?<![a-z0-9])tz(?![a-z0-9])"
)

# Documentation / engineering-discipline path context. Boundary-anchored so
# "pd" cannot fire inside a longer token. Deliberately excluded, because the
# audit measured them producing false positives: change orders (změnová
# řízení), offers, contracts, BOZP, and site-meeting folders.
_DOCUMENTATION_PATH_CONTEXT = re.compile(
    r"(?<![a-z0-9])"
    r"(?:dokumentace|pd|statika|tzb|vzt|zamereni|piloty|zakladani)"
    r"(?![a-z0-9])"
)

# Floor / level notation. The `\b` form used elsewhere in the repo cannot work
# on filenames: "_" is a word character, so `\b\d+\.pp` never fires on
# "_Tvar_stropu_3.PP". Measured against the production index this pattern finds
# 175 documents where the `\b` variant finds 92, with 0 false positives among
# the 83 extra hits. The dot is optional because "3PP" occurs in 90 documents.
_FLOOR = re.compile(r"(?<![0-9a-z])(\d{1,2})\s*\.?\s*(pp|np)(?![0-9a-z])")

_WORD = re.compile(r"[a-z]+")


def compose(text: str) -> str:
    """NFC-compose. Mandatory before tokenizing macOS (NFD) filenames."""
    return unicodedata.normalize("NFC", text or "")


def fold(text: str) -> str:
    """Casefold and drop diacritics. Matching only - never a canonical value."""
    return "".join(
        c for c in unicodedata.normalize("NFKD", compose(text).casefold())
        if not unicodedata.combining(c)
    )


def _surface_words(filename: str) -> set[str]:
    """Alphabetic tokens of a folded filename, extension included.

    The extension is kept because stripping it first would lose the level in a
    name ending "3.PP" - ".PP" looks like a suffix - and no document extension
    in this corpus collides with a surface below.
    """
    return set(_WORD.findall(fold(filename)))


def is_supported_floor(digits: str) -> bool:
    """False for a two-digit leading zero such as "03.PP".

    That spelling occurs 0 times in 6380 production documents, so accepting it
    would be a guess about a floor label nobody writes. A false negative is the
    documented preference.
    """
    return not (len(digits) == 2 and digits.startswith("0"))


def has_drawing_type_signal(filename: str) -> bool:
    """True when the filename names a kind of drawing (půdorys, řez, ...)."""
    return bool(_surface_words(filename) & DRAWING_TYPE_SURFACES)


def has_structural_element_signal(filename: str) -> bool:
    """True when the filename names a structural element (výztuž, strop, ...)."""
    return bool(_surface_words(filename) & STRUCTURAL_ELEMENT_SURFACES)


def has_floor_signal(filename: str) -> bool:
    """True when the filename carries a usable floor label such as "3.PP"."""
    return any(is_supported_floor(digits)
               for digits, _suffix in _FLOOR.findall(fold(filename)))


def has_production_stage_code(filename: str) -> bool:
    """True for a VTD / DSPS production or as-built drawing-package code."""
    return bool(_STAGE_CODE.search(fold(filename)))


def has_administrative_noun(filename: str) -> bool:
    """True when the filename describes a report/protocol/offer/contract."""
    return bool(_ADMINISTRATIVE_NOUN.search(fold(filename)))


def has_documentation_path_context(relative_path: str) -> bool:
    """True when the folder chain is design documentation or a discipline."""
    return bool(_DOCUMENTATION_PATH_CONTEXT.search(fold(relative_path)))
