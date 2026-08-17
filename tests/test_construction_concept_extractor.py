"""PR9.8.2 — deterministic identity extraction from filename / path / class.

Pure unit tests: no database, no index, no embeddings. Every expected surface
below was measured against the production index (6380 documents) during the
PR9.8.2 preflight; the counts are quoted in construction_concept_extractor.py.
"""
from __future__ import annotations

import unicodedata

import construction_concept_extractor as ex
import construction_knowledge as ck
import document_class_affinity as dca

# The two real documents behind the acceptance invariant of PR9.8.2. The KD
# minutes outranked the drawing on "najdi výkres monolitu 3.PP" precisely because
# its BODY mentions monolit/výkres/tvar/strop/statika, which the drawing's OCR
# does not. Identity must therefore come from name/path/class only.
TARGET_NAME = "D.1.2.02_-_Tvar_stropu_3.PP.pdf"
TARGET_PATH = (
    "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/101_Tendrová dokumentace/"
    "UR+SP_SRB_5.12.24/ND_Garaze_UR+SP/D1_2_Statika/Statika/"
    "D.1.2.02_-_Tvar_stropu_3.PP.pdf"
)
KD_NAME = "260728_NDS_přístavba zázemí KD č.80.xlsx"
KD_PATH = (
    "02_REALIZACE PROJEKTU/08_RIZENI PROJEKTU/01_KONTROLNÍ DNY/80.KD/"
    "260728_NDS_přístavba zázemí KD č.80.xlsx"
)
# Body text of the KD minutes, quoted only to prove it is not an input.
KD_BODY = "monolit výkres tvar strop statika bednění betonáž železobeton"


def extract(name: str, path: str = "", document_class: str | None = None):
    return ex.extract_document_identity_concepts(
        filename=name, relative_path=path, document_class=document_class
    )


def canonicals(name: str, path: str = "", document_class: str | None = None) -> set[str]:
    return {c.canonical_text for c in extract(name, path, document_class)}


def floors(name: str) -> list[str]:
    return [
        c.canonical_text
        for c in extract(name)
        if c.category_code == ex.CATEGORY_LOCATION_LEVEL
    ]


# --- 1. target drawing -------------------------------------------------------


def test_target_drawing_identity_needs_no_body_text():
    got = canonicals(TARGET_NAME, TARGET_PATH, "DRAWING")
    assert {"DRAWING", "statika", "tvar", "strop", "3.PP"} <= got


def test_target_drawing_emits_sheet_code():
    codes = {
        c.canonical_text
        for c in extract(TARGET_NAME, TARGET_PATH, "DRAWING")
        if c.source_ref == "drawing_code"
    }
    assert codes == {"d.1.2.02"}


def test_target_drawing_does_not_invent_related_terms():
    """monolit / bednění / betonáž / železobeton are future RELATIONS, not identity."""
    got = canonicals(TARGET_NAME, TARGET_PATH, "DRAWING")
    assert got.isdisjoint({"monolit", "bednění", "betonáž", "železobeton", "ŽB"})


def test_categories_of_target_concepts_are_from_the_supported_set():
    supported = set(ex.CATEGORY_NAMES)
    assert {c.category_code for c in extract(TARGET_NAME, TARGET_PATH, "DRAWING")} <= supported


# --- 2-4. floor / level ------------------------------------------------------


def test_floor_from_underscore_filename():
    """The repo's other \\b-anchored floor pattern cannot do this: _ is a word char."""
    assert floors("_Tvar_stropu_3.PP.pdf") == ["3.PP"]
    assert floors(TARGET_NAME) == ["3.PP"]


def test_floor_space_separated_form():
    assert floors("3 pp") == ["3.PP"]
    assert floors("Pudorys 3 NP.pdf") == ["3.NP"]


def test_floor_bare_and_no_separator_forms():
    assert floors("3.PP") == ["3.PP"]
    assert floors("Pudorys 2PP.pdf") == ["2.PP"]     # 90 documents use this form
    assert floors("D.1.4.f.5_Pudorys 3NP.pdf") == ["3.NP"]


def test_floor_does_not_match_inside_alphanumeric_code():
    for name in ("x3ppy.pdf", "a3.pp.pdf", "TOPPING.pdf", "APP.pdf", "NPU.pdf",
                 "1np2.pdf", "report2.png", "NOT123456.pdf"):
        assert floors(name) == [], name


def test_floor_leading_zero_form_is_not_supported():
    """0 occurrences in 6380 documents, so folding 03.PP -> 3.PP would be a guess."""
    assert floors("03.PP.pdf") == []
    assert ex.canonical_floor("03", "pp") is None
    assert ex.canonical_floor("3", "pp") == "3.PP"


def test_sheet_code_is_not_read_as_a_floor():
    assert floors("D.1.2.02_-_Tvar_desky.pdf") == []


# --- 5-8. path normalization -------------------------------------------------


def test_ordinal_prefix_segment_converges_on_bare_segment():
    assert ex.normalize_path_segment("01_statika") == "statika"
    assert ex.normalize_path_segment("01_Statika") == "statika"
    assert ex.normalize_path_segment("Statika") == "statika"
    assert ex.normalize_path_segment("03_VZT") == "vzt"


def test_documentation_code_prefix_segments():
    assert ex.normalize_path_segment("D12_Statika") == "statika"
    assert ex.normalize_path_segment("D1_2_Statika") == "statika"
    assert ex.normalize_path_segment("D14_TZB") == "tzb"
    assert ex.normalize_path_segment("D1_4_TZB") == "tzb"


def test_not_convention_token_is_removed_only_as_a_whole_token():
    assert ex.normalize_path_segment("statika_NOT250513") == "statika"
    assert ex.normalize_path_segment("ZSJ_NOT243136_Zakládání Group") == "zsj zakladani group"
    # Must not eat a substring of a legitimate word.
    assert ex.normalize_path_segment("notebook") == "notebook"
    assert ex.normalize_path_segment("nota") == "nota"
    assert ex.normalize_path_segment("not") == "not"
    assert ex.normalize_path_segment("NOT12") == "not12"       # too few digits


def test_path_normalization_does_not_merge_unrelated_segments():
    """Measured counter-examples: a person name, a date folder, a 3-digit ordinal."""
    assert ex.normalize_path_segment("21_DPS statika_J. Kovářů_NOT250513") == "dps statika j kovaru"
    assert ex.normalize_path_segment("101_Tendrová dokumentace") == "101 tendrova dokumentace"
    assert ex.normalize_path_segment("07_05_2025") == "05 2025"
    assert ex.normalize_path_segment("02_PD_TZB") == "pd tzb"


def test_multi_word_segment_yields_no_discipline():
    """Preferring a false negative: DPS statika + a name must not become statika."""
    got = canonicals("x.pdf", "21_DPS statika_J. Kovářů_NOT250513/x.pdf")
    assert "statika" not in got
    assert got == set()


def test_discipline_seed_tokens_each_extract():
    assert canonicals("x.pdf", "01_Statika/x.pdf") == {"statika"}
    assert canonicals("x.pdf", "D14_TZB/x.pdf") == {"TZB"}
    assert canonicals("x.pdf", "03_VZT/x.pdf") == {"VZT"}


def test_unknown_path_segments_produce_no_concepts():
    """Only seeded disciplines are emitted, so no path node graph is invented."""
    assert canonicals("x.pdf", "80.KD/x.pdf") == set()
    assert canonicals("x.pdf", "02_REALIZACE PROJEKTU/09_2025/x.pdf") == set()


def test_filename_segment_of_the_path_is_not_reused_as_a_path_concept():
    got = [c for c in extract("Statika.pdf", "a/Statika.pdf") if c.source_type == ex.SOURCE_PATH]
    assert got == []


# --- 9-11. document class ----------------------------------------------------


def test_document_class_drawing_becomes_document_type_concept():
    rows = [c for c in extract(TARGET_NAME, TARGET_PATH, "DRAWING")
            if c.source_type == ex.SOURCE_DOCUMENT_CLASS]
    assert len(rows) == 1
    assert rows[0].canonical_text == "DRAWING"
    assert rows[0].category_code == ex.CATEGORY_DOCUMENT_TYPE
    assert rows[0].confidence == ex.DOCUMENT_CLASS_CONFIDENCE


def test_document_class_minutes_becomes_document_type_concept():
    rows = [c for c in extract(KD_NAME, KD_PATH, "MINUTES")
            if c.source_type == ex.SOURCE_DOCUMENT_CLASS]
    assert [(r.canonical_text, r.category_code) for r in rows] == [
        ("MINUTES", ex.CATEGORY_DOCUMENT_TYPE)
    ]


def test_unknown_or_missing_document_class_is_not_a_concept():
    for value in (None, "", "   ", "UNKNOWN", "unknown"):
        assert [c for c in extract("x.pdf", "", value)
                if c.source_type == ex.SOURCE_DOCUMENT_CLASS] == []


def test_document_class_uses_the_existing_classifier_verbatim():
    """No second classifier: whatever classify_document says is what is stored."""
    for name, path in ((TARGET_NAME, TARGET_PATH), (KD_NAME, KD_PATH)):
        expected = dca.classify_document(name, path).value
        rows = [c for c in extract(name, path, expected)
                if c.source_type == ex.SOURCE_DOCUMENT_CLASS]
        assert [r.canonical_text for r in rows] == [expected]


def test_kd_minutes_gets_no_drawing_identity_from_its_body():
    """THE acceptance invariant of PR9.8.2."""
    got = canonicals(KD_NAME, KD_PATH, dca.classify_document(KD_NAME, KD_PATH).value)
    assert got == {"MINUTES"}
    assert got.isdisjoint({"DRAWING", "tvar", "strop", "monolit", "statika", "3.PP"})
    # The body text really does contain every one of those terms.
    for term in ("monolit", "výkres", "tvar", "strop", "statika"):
        assert term in KD_BODY


def test_extractor_has_no_body_parameter():
    """Structural guard: body cannot be passed in even by mistake."""
    import inspect

    parameters = inspect.signature(ex.extract_document_identity_concepts).parameters
    assert set(parameters) == {"filename", "relative_path", "document_class"}
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters.values())


# --- 12-14. determinism, dedup, no prefix merge ------------------------------


def test_output_order_is_deterministic_and_sorted():
    first = extract(TARGET_NAME, TARGET_PATH, "DRAWING")
    second = extract(TARGET_NAME, TARGET_PATH, "DRAWING")
    assert first == second
    assert [c.key for c in first] == sorted(c.key for c in first)


def test_repeated_term_in_one_source_is_deduplicated_with_occurrences():
    rows = [c for c in extract("Tvar_stropu_a_tvar_desky.pdf")
            if c.canonical_text == "tvar"]
    assert len(rows) == 1
    assert rows[0].occurrences == 2


def test_same_discipline_in_two_folders_stays_two_attributable_rows():
    rows = [c for c in extract(TARGET_NAME, TARGET_PATH, "DRAWING")
            if c.canonical_text == "statika"]
    assert len(rows) == 2
    assert sorted(r.source_ref for r in rows) == ["d1_2_statika", "statika"]


def test_evidence_keys_are_unique_so_inserts_cannot_conflict():
    concepts = extract(TARGET_NAME, TARGET_PATH, "DRAWING")
    assert len({c.key for c in concepts}) == len(concepts)


def test_no_prefix_merge_false_positives():
    """A >=4-char prefix rule would turn each of these into a construction term."""
    assert canonicals("Zakladni_udaje.pdf") == set()        # základní != základ
    assert canonicals("Zakládání_group.pdf") == set()       # zakládání != základ
    assert canonicals("betonpumpa.pdf") == set()
    assert canonicals("rezbb.pdf") == set()
    assert canonicals("rezaa.pdf") == set()
    assert canonicals("sloupec.pdf") == set()
    assert canonicals("rezidence.pdf") == set()
    assert canonicals("rezerva.pdf") == set()


def test_attested_inflections_reach_the_canonical_term():
    assert "strop" in canonicals("Tvar_stropu.pdf")
    assert "strop" in canonicals("strop.pdf")
    assert "sloup" in canonicals("Vyztuz_sloupu.pdf")
    assert "výztuž" in canonicals("Vyztuz_sloupu.pdf")
    assert "řez" in canonicals("Rezy_A_B.pdf")
    assert "půdorys" in canonicals("Pudorysy.pdf")
    assert "detail" in canonicals("Detaily.pdf")
    assert "schéma" in canonicals("Schemata.pdf")
    assert "patka" in canonicals("Patky.pdf")
    assert "stěna" in canonicals("Tvar_sten.pdf")


# --- 15. diacritics / normalization semantics --------------------------------


def test_diacritic_and_ascii_spellings_reach_one_canonical_term():
    assert canonicals("Vyztuz.pdf") == canonicals("Výztuž.pdf") == {"výztuž"}
    assert canonicals("Pudorys.pdf") == canonicals("Půdorys.pdf") == {"půdorys"}
    assert canonicals("Rez.pdf") == canonicals("Řez.pdf") == {"řez"}
    assert canonicals("Schema.pdf") == canonicals("Schéma.pdf") == {"schéma"}


def test_nfd_input_behaves_like_nfc():
    """2785 of 6380 production filenames are NFD-decomposed by macOS."""
    name = "Výztuž_Půdorys_2.NP.pdf"
    nfc = unicodedata.normalize("NFC", name)
    nfd = unicodedata.normalize("NFD", name)
    assert nfc != nfd
    assert canonicals(nfd) == canonicals(nfc) == {"výztuž", "půdorys", "2.NP"}


def test_nfd_path_segment_behaves_like_nfc():
    segment = unicodedata.normalize("NFD", "01_Statika")
    assert ex.normalize_path_segment(segment) == "statika"


def test_canonical_text_survives_knowledge_normalization_unchanged():
    """Diacritics are preserved by construction_knowledge, so canonicals must be stable."""
    for concept in extract(TARGET_NAME, TARGET_PATH, "DRAWING"):
        normalized = ck.normalize_construction_term(concept.canonical_text)
        assert normalized == ck.normalize_construction_term(normalized)
        assert normalized != ""
    assert ck.normalize_construction_term("výztuž") == "výztuž"
    assert ck.normalize_construction_term("výztuž") != ck.normalize_construction_term("vyztuz")


def test_confidences_are_documented_constants_in_range():
    for concept in extract(TARGET_NAME, TARGET_PATH, "DRAWING"):
        assert 0.0 <= concept.confidence <= 1.0
        assert concept.confidence in {
            ex.DRAWING_CODE_CONFIDENCE,
            ex.FILENAME_TERM_CONFIDENCE,
            ex.FLOOR_CONFIDENCE,
            ex.DOCUMENT_CLASS_CONFIDENCE,
            ex.PATH_DISCIPLINE_CONFIDENCE,
        }


def test_ranking_bonuses_are_never_reused_as_confidence():
    """Invariant 1: search ranking must not become knowledge evidence."""
    assert ex.PATH_DISCIPLINE_CONFIDENCE != dca.CLASS_MATCH_BONUS
    assert ex.DOCUMENT_CLASS_CONFIDENCE != dca.CLASS_MATCH_BONUS


def test_source_types_are_accepted_by_the_schema():
    for concept in extract(TARGET_NAME, TARGET_PATH, "DRAWING"):
        assert concept.source_type in ck.EVIDENCE_SOURCE_TYPES
    assert "body" not in ck.EVIDENCE_SOURCE_TYPES
    assert "heading" not in ck.EVIDENCE_SOURCE_TYPES


def test_empty_inputs_are_safe():
    assert extract("") == []
    assert extract("", "", None) == []
    assert extract("x.pdf") == []
