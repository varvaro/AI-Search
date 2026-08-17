"""PR9.8.2 — deterministic construction identity extraction.

Pure function library: no database, no model, no network, no LLM. The only inputs
are a filename, a relative path, and an already-computed document class, so the
cost is O(len(filename) + len(relative_path)) and body text is not even reachable
from here.

Does NOT:
  * read chunk body, chunk heading, OCR text, or embeddings
  * classify documents (the caller passes the class produced by
    document_class_affinity.classify_document - this module never adds a second
    classifier)
  * stem, lemmatize, or merge tokens by shared prefix
  * infer relations, synonyms, or query expansions

Why body text is excluded (measured on the production index, 6380 documents):
the KD minutes that outrank the correct drawing mention "monolit" 60x, "vykres"
36x, "tvar" 24x, "strop" 16x and "statika" 8x in body text, while the correct
drawing D.1.2.02_-_Tvar_stropu_3.PP.pdf contains each of them 0x. Body frequency
therefore inverts identity and may never produce it.

Why surfaces are an explicit attested map rather than prefix or suffix matching
(measured over all 6380 filenames): a naive "token startswith seed" rule turns
"zakladni" (základní = basic) into "základ" (foundation), "betonpumpa" (concrete
pump) into "beton", and "rezbb"/"rezaa" (sheet numbering) into "řez". Every
surface below is a spelling that actually occurs in the corpus.

Why NFC normalization is mandatory: 2785 of 6380 document names are stored
NFD-decomposed by macOS, so "Půdorys" is P + u + U+030A + dorys. Tokenizing
before composing splits it into "P", "u", "dorys" and loses the term.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace

# Category codes. Deliberately generic: no project, company, or person names.
# DRAWING_CODE holds document sheet numbers: a code is a NAME, not a term, and
# PR9.8.3 gave it its own category so a consumer can tell the two apart.
# UNCLASSIFIED remains the PR9.8.1 seed row and is now emitted by nothing here -
# it stays as the schema's fallback category, not as a dumping ground.
CATEGORY_DISCIPLINE = "DISCIPLINE"
CATEGORY_DOCUMENT_TYPE = "DOCUMENT_TYPE"
CATEGORY_DRAWING_TYPE = "DRAWING_TYPE"
CATEGORY_STRUCTURAL_ELEMENT = "STRUCTURAL_ELEMENT"
CATEGORY_LOCATION_LEVEL = "LOCATION_LEVEL"
CATEGORY_DRAWING_CODE = "DRAWING_CODE"
CATEGORY_UNCLASSIFIED = "UNCLASSIFIED"

CATEGORY_NAMES: dict[str, str] = {
    CATEGORY_DISCIPLINE: "Discipline",
    CATEGORY_DOCUMENT_TYPE: "Document type",
    CATEGORY_DRAWING_TYPE: "Drawing type",
    CATEGORY_STRUCTURAL_ELEMENT: "Structural element",
    CATEGORY_LOCATION_LEVEL: "Location level",
    CATEGORY_DRAWING_CODE: "Drawing / document code",
    CATEGORY_UNCLASSIFIED: "Unclassified",
}

SOURCE_FILENAME = "filename"
SOURCE_PATH = "path"
SOURCE_DOCUMENT_CLASS = "document_class"

# Documented constants, not probabilities. There is no calibrated model behind
# any of these, and a ranking bonus must never be reused as a confidence (that
# would launder search output into evidence). The ordering encodes one measured
# fact only: a term in the filename identifies the document more reliably than
# the folder it happens to sit in.
DRAWING_CODE_CONFIDENCE = 0.95
FILENAME_TERM_CONFIDENCE = 0.90
FLOOR_CONFIDENCE = 0.90
DOCUMENT_CLASS_CONFIDENCE = 0.90
PATH_DISCIPLINE_CONFIDENCE = 0.70

# Attested filename surfaces -> canonical term. Left column is the diacritics
# folded spelling, so both "Výztuž" and "Vyztuz" reach the same canonical
# "výztuž"; the canonical keeps its diacritics because
# construction_knowledge.normalize_construction_term preserves them.
# Corpus counts (filename tokens, 6380 documents) in the comments.
_FILENAME_TERMS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("tvar", CATEGORY_DRAWING_TYPE, ("tvar",)),                      # tvar x25
    ("řez", CATEGORY_DRAWING_TYPE, ("rez", "rezy")),                 # řez x8 rez x22 řezy x15 rezy x4
    ("půdorys", CATEGORY_DRAWING_TYPE, ("pudorys", "pudorysy")),     # půdorys x48 pudorys x9 půdorysy x3
    ("detail", CATEGORY_DRAWING_TYPE, ("detail", "detaily")),        # detail x23 detaily x5
    ("schéma", CATEGORY_DRAWING_TYPE, ("schema", "schemata")),       # schéma x17 schema x11
    ("strop", CATEGORY_STRUCTURAL_ELEMENT, ("strop", "stropu")),             # stropu x12 strop x1
    ("stěna", CATEGORY_STRUCTURAL_ELEMENT, ("stena", "sten")),               # sten x18 stena x1
    ("sloup", CATEGORY_STRUCTURAL_ELEMENT, ("sloupu", "sloupy")),            # sloupu x42 sloupy x2
    ("výztuž", CATEGORY_STRUCTURAL_ELEMENT, ("vyztuz", "vyztuze")),          # vyztuz x47 vyztuze x5
    ("základ", CATEGORY_STRUCTURAL_ELEMENT, ("zakladu",)),                   # zakladu x6
    ("patka", CATEGORY_STRUCTURAL_ELEMENT, ("patky",)),                      # patky x7
)

# PR9.8.3 removed the bare surface "zaklad". Measured over all 6380 filenames it
# matched 4 documents and 2 of them were "00_Základ dokumentace BOZP, PO", where
# "základ" is *basis*, not *foundation* - the word is genuinely ambiguous in
# Czech and only the inflected forms are not. Dropping the bare form also loses
# "ZL 024 Odřezání základ. říms" (an abbreviation of "základových"), which is an
# accepted false negative: no context disambiguator is introduced here.
# "zakladu" is kept and covers both "základu" and "základů" after folding.
#
# PR9.8.3 also removed four surfaces measured at 0 corpus matches - "patka",
# "sloup", "steny" and "stropy". The CANONICAL terms patka, sloup, stěna and
# strop are untouched; only spellings that never occur were dropped, so no
# document loses a concept.

# Built once. "zakladni" (základní) and "zakladani" (zakládání) are deliberately
# absent: they are different words that a prefix rule would collapse into
# "základ". See the module docstring.
_SURFACE_TO_TERM: dict[str, tuple[str, str]] = {
    surface: (canonical, category)
    for canonical, category, surfaces in _FILENAME_TERMS
    for surface in surfaces
}

# Path disciplines. Small on purpose (§ "5 safe professions beats 100
# speculative"): each entry is an unambiguous Czech engineering discipline that
# appears as a whole path segment after conservative normalization. Corpus
# evidence: statika 107 documents, TZB 63, VZT 11.
_PATH_DISCIPLINES: dict[str, str] = {
    "statika": "statika",
    "tzb": "TZB",
    "vzt": "VZT",
}

# Drawing sheet code, e.g. "D.1.2.02". Mirrors document_class_affinity._D_DRAWING_CODE
# so the two cannot disagree about what a sheet code looks like.
_DRAWING_CODE = re.compile(r"(?<![a-z0-9])([a-z]\.\d+(?:\.\d+){1,4})(?![a-z0-9])")

# Floor / level. The `\b` form used elsewhere in the repo cannot work here:
# "_" is a word character, so `\b\d+\.pp` never fires on "_Tvar_stropu_3.PP".
# Measured against the production index: this pattern finds 175 documents where
# the `\b` variant finds 92, and 0 of the 83 extra hits are false positives.
# The dot is optional because "3PP" occurs in 90 documents; whitespace is
# tolerated for robustness even though "3 PP" occurs in 0.
_FLOOR = re.compile(r"(?<![0-9a-z])(\d{1,2})\s*\.?\s*(pp|np)(?![0-9a-z])")

_ORDINAL_PREFIX = re.compile(r"^\d{1,2}[_\-.\s]+")
_DOC_CODE_PREFIX = re.compile(r"^[a-z]\d{1,2}(?:_\d{1,2})?[_\-.\s]+")
_NOT_TOKEN = re.compile(r"(?<![a-z0-9])not\d{3,}(?![a-z0-9])")
_SEPARATORS = re.compile(r"[_\-.\s]+")
_SINGLE_WORD = re.compile(r"^[a-z]+$")
_WORD = re.compile(r"[a-z]+")
_PATH_SPLIT = re.compile(r"[/\\]+")


def compose(text: str) -> str:
    """NFC-compose. Mandatory before tokenizing macOS (NFD) filenames."""
    return unicodedata.normalize("NFC", text or "")


def fold(text: str) -> str:
    """Casefold and drop diacritics. Matching only - never a canonical value."""
    return "".join(
        c for c in unicodedata.normalize("NFKD", compose(text).casefold())
        if not unicodedata.combining(c)
    )


@dataclass(frozen=True)
class ExtractedConcept:
    """One deterministic identity fact about a document."""

    canonical_text: str
    category_code: str
    source_type: str
    source_ref: str
    raw_value: str
    confidence: float
    occurrences: int = 1

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.source_type, self.category_code, self.canonical_text, self.source_ref)


def canonical_floor(digits: str, suffix: str) -> str | None:
    """Canonical level label, e.g. ("3","pp") -> "3.PP"; None when unsupported.

    A two-digit leading zero ("03.PP") is rejected rather than folded to "3.PP":
    it occurs 0 times in 6380 production documents, so any folding rule would be
    a guess, and a false negative is cheaper than inventing a second spelling of
    the same floor. See the module docstring on preferring false negatives.
    """
    if len(digits) == 2 and digits.startswith("0"):
        return None
    return f"{digits}.{suffix.upper()}"


def normalize_path_segment(segment: str) -> str:
    """Conservative folded normalization of one path segment.

    Only three rules, each backed by measured segments:
      * standalone NOT###### convention token removed anywhere in the segment
        (75 segments; anchoring it to the end left 30+ codes untouched)
      * leading ordinal prefix "01_" / "03." removed (346 segments)
      * leading documentation code prefix "D12_" / "D1_2_" removed
        (D12_Statika 27, D1_2_Statika 13, D14_TZB 33, D1_4_TZB 30)

    Everything else is left alone. There is deliberately no general "strip
    anything before a known word" and no general number/code stripping, so
    "21_DPS statika_J. Kovářů_NOT250513" stays a multi-word segment and yields
    no discipline - a false negative, which is the documented preference.
    """
    folded = _NOT_TOKEN.sub(" ", fold(segment)).strip()
    folded = _ORDINAL_PREFIX.sub("", folded, count=1)
    folded = _DOC_CODE_PREFIX.sub("", folded, count=1)
    return _SEPARATORS.sub(" ", folded).strip()


def _filename_concepts(filename: str) -> list[ExtractedConcept]:
    # The whole filename, extension included. Stripping the suffix first would
    # lose the level in a name like "3.PP" (".PP" looks like an extension), and
    # no document extension in this corpus collides with a term surface, a sheet
    # code, or a floor label.
    folded = fold(filename)
    found: list[ExtractedConcept] = []

    match = _DRAWING_CODE.search(folded)
    if match:
        found.append(
            ExtractedConcept(
                canonical_text=match.group(1),
                # PR9.8.3: DRAWING_CODE, not UNCLASSIFIED. All 29 codes the regex
                # emits over the production corpus are document sheet numbers
                # ("D.1.2.02", "D.1.4"); the single non-drawing one,
                # "Q.1040354.1.01", is an offer number, i.e. still a document
                # code. Keeping them in UNCLASSIFIED mixed identifiers with
                # genuinely uncategorised concepts, so a future consumer could
                # not tell a name from a term. Semantics only - a code is still
                # identity evidence and this implies no relation.
                category_code=CATEGORY_DRAWING_CODE,
                source_type=SOURCE_FILENAME,
                source_ref="drawing_code",
                raw_value=match.group(1),
                confidence=DRAWING_CODE_CONFIDENCE,
            )
        )

    for word in _WORD.findall(folded):
        term = _SURFACE_TO_TERM.get(word)
        if term is None:
            continue
        canonical, category = term
        found.append(
            ExtractedConcept(
                canonical_text=canonical,
                category_code=category,
                source_type=SOURCE_FILENAME,
                source_ref="term",
                raw_value=word,
                confidence=FILENAME_TERM_CONFIDENCE,
            )
        )

    for digits, suffix in _FLOOR.findall(folded):
        label = canonical_floor(digits, suffix)
        if label is None:
            continue
        found.append(
            ExtractedConcept(
                canonical_text=label,
                category_code=CATEGORY_LOCATION_LEVEL,
                source_type=SOURCE_FILENAME,
                source_ref="floor",
                raw_value=f"{digits}{suffix}",
                confidence=FLOOR_CONFIDENCE,
            )
        )
    return found


def _path_concepts(relative_path: str) -> list[ExtractedConcept]:
    parts = [p for p in _PATH_SPLIT.split(compose(relative_path)) if p]
    found: list[ExtractedConcept] = []
    # parts[-1] is the filename itself; filename rules own it.
    for segment in parts[:-1]:
        normalized = normalize_path_segment(segment)
        if not _SINGLE_WORD.match(normalized):
            continue
        canonical = _PATH_DISCIPLINES.get(normalized)
        if canonical is None:
            continue
        found.append(
            ExtractedConcept(
                canonical_text=canonical,
                category_code=CATEGORY_DISCIPLINE,
                source_type=SOURCE_PATH,
                # The folded segment, not the normalized token: "D1_2_Statika"
                # and "Statika" are two attributable folders, so they stay two
                # evidence rows instead of collapsing into one.
                source_ref=fold(segment),
                raw_value=segment,
                confidence=PATH_DISCIPLINE_CONFIDENCE,
            )
        )
    return found


def _document_class_concepts(document_class: str | None) -> list[ExtractedConcept]:
    value = (document_class or "").strip()
    if not value or value.upper() == "UNKNOWN":
        return []
    return [
        ExtractedConcept(
            canonical_text=value.upper(),
            category_code=CATEGORY_DOCUMENT_TYPE,
            source_type=SOURCE_DOCUMENT_CLASS,
            source_ref="",
            raw_value=value,
            confidence=DOCUMENT_CLASS_CONFIDENCE,
        )
    ]


def _merge(concepts: list[ExtractedConcept]) -> list[ExtractedConcept]:
    """Deduplicate on the evidence key; sum occurrences, keep max confidence.

    The key mirrors concept_evidence's UNIQUE(document_id, term_id, source_type,
    source_ref), so a merged list can never raise IntegrityError on insert.
    """
    merged: dict[tuple[str, str, str, str], ExtractedConcept] = {}
    for concept in concepts:
        current = merged.get(concept.key)
        if current is None:
            merged[concept.key] = concept
            continue
        merged[concept.key] = replace(
            current,
            occurrences=current.occurrences + concept.occurrences,
            confidence=max(current.confidence, concept.confidence),
        )
    return [merged[key] for key in sorted(merged)]


def extract_document_identity_concepts(
    *,
    filename: str,
    relative_path: str = "",
    document_class: str | None = None,
) -> list[ExtractedConcept]:
    """Identity concepts of one document from filename, path, and class only.

    Deterministic, deduplicated, and sorted by
    (source_type, category_code, canonical_text, source_ref). Body text is not a
    parameter, so no caller can accidentally feed chunk content in.
    """
    return _merge(
        _document_class_concepts(document_class)
        + _filename_concepts(filename)
        + _path_concepts(relative_path)
    )
