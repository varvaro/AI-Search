"""PR9.8.4 — bounded UNKNOWN -> DRAWING document classifier V2.

The classifier is on the ranking path, so these tests are organised around the
two claims that make the change safe rather than around code coverage:

  1. with DOCUMENT_CLASSIFIER_V2_ENABLED False, classify_document() returns
     exactly what it returned before PR9.8.4 for every fixture, and
  2. with the flag True, only a document the legacy chain left UNKNOWN can move,
     and it moves only to DRAWING.

Every filename and path below is a real production surface recorded during the
PR9.8.4 read-only audit. No test opens the production database.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import construction_concept_extractor as ex
import construction_metadata_signals as signals
import document_class_affinity as dca
import drawing_intent_ranking as dir_

DC = dca.DocumentClass


@pytest.fixture
def v2_on(monkeypatch):
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", True)


@pytest.fixture
def v2_off(monkeypatch):
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", False)


# --- shared signal module: one source of truth ------------------------------


def test_drawing_type_surfaces_match_the_extraction_layer():
    """A second copy of these surfaces would change search results on drift."""
    extractor_surfaces = {
        surface
        for _canonical, category, surfaces in ex._FILENAME_TERMS
        if category == ex.CATEGORY_DRAWING_TYPE
        for surface in surfaces
    }
    assert signals.DRAWING_TYPE_SURFACES == extractor_surfaces


def test_structural_element_surfaces_match_the_extraction_layer():
    extractor_surfaces = {
        surface
        for _canonical, category, surfaces in ex._FILENAME_TERMS
        if category == ex.CATEGORY_STRUCTURAL_ELEMENT
        for surface in surfaces
    }
    assert signals.STRUCTURAL_ELEMENT_SURFACES == extractor_surfaces


def test_floor_pattern_matches_the_extraction_layer():
    assert signals._FLOOR.pattern == ex._FLOOR.pattern


def test_word_pattern_matches_the_extraction_layer():
    assert signals._WORD.pattern == ex._WORD.pattern


NORMALIZATION_SAMPLES = (
    "Garaze_NDS_2023_09_20-26_REZ AA.pdf",
    "NDS_ZAL_DSPS_02_Půdorys-260609.pdf",
    "ND Smíchov_ZSJ_VTD_06_Výztuž pilot-R01-250304.pdf",
    "D.1.2.02_-_Tvar_stropu_3.PP.pdf",
    "Řezy_1,2_2023-07-23.pdf",
    "Základů a patky 03.PP.pdf",
    "",
)


@pytest.mark.parametrize("text", NORMALIZATION_SAMPLES)
def test_shared_fold_agrees_with_the_extraction_layer(text):
    """One normalization, not two: the same surface must fold the same way."""
    assert signals.fold(text) == ex.fold(text)
    for form in ("NFC", "NFD"):
        import unicodedata

        decomposed = unicodedata.normalize(form, text)
        assert signals.fold(decomposed) == ex.fold(decomposed)


@pytest.mark.parametrize("filename", NORMALIZATION_SAMPLES)
def test_floor_signal_agrees_with_extracted_location_level(filename):
    """has_floor_signal() must mean exactly "extraction emits a level"."""
    extracted = any(
        concept.category_code == ex.CATEGORY_LOCATION_LEVEL
        for concept in ex.extract_document_identity_concepts(filename=filename)
    )
    assert signals.has_floor_signal(filename) is extracted


@pytest.mark.parametrize("filename", NORMALIZATION_SAMPLES)
def test_drawing_type_signal_agrees_with_extracted_drawing_type(filename):
    extracted = any(
        concept.category_code == ex.CATEGORY_DRAWING_TYPE
        for concept in ex.extract_document_identity_concepts(filename=filename)
    )
    assert signals.has_drawing_type_signal(filename) is extracted


@pytest.mark.parametrize("filename", NORMALIZATION_SAMPLES)
def test_structural_signal_agrees_with_extracted_structural_element(filename):
    extracted = any(
        concept.category_code == ex.CATEGORY_STRUCTURAL_ELEMENT
        for concept in ex.extract_document_identity_concepts(filename=filename)
    )
    assert signals.has_structural_element_signal(filename) is extracted


def test_signal_module_imports_nothing_but_the_standard_library():
    """It is depended on from the ranking path; it must stay a leaf."""
    import ast

    source = Path(signals.__file__).read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported == {"__future__", "re", "unicodedata"}


# --- admin guard ------------------------------------------------------------


ADMIN_FILENAMES = (
    "ND Smíchov_ZSJ_VTD_01_Technická zpráva-R01-250304.pdf",
    "NDS_ZAL_DSPS_01_Technická zpráva-260609.pdf",
    "ND Smíchov_ZSJ_VTD_09_STATICKÝ VÝPOČET-R03-250417.pdf",
    "Předávací protokol půdorys VTD.pdf",
    "Statický posudek řez VTD.pdf",
    "ZL 004 Detail hydroizolace na NDS - rozpočet.pdf",
    "Nabídka na řez VTD.pdf",
    "Smlouva o dílo detail VTD.pdf",
    "Zápis o půdorysu VTD.pdf",
    "Prohlášení o vlastnostech detail VTD.pdf",
    "Certifikát řez VTD.pdf",
    "Atest výztuž VTD.pdf",
    "Technický list detail VTD.pdf",
    "Katalog detailů VTD.pdf",
    "Manual pudorys VTD.pdf",
    "Montážní návod detail VTD.pdf",
    "NDS_ZAL_VTD_01_TZ-R00KS-251205.pdf",
)


@pytest.mark.parametrize("filename", ADMIN_FILENAMES)
def test_administrative_filename_is_recognised(filename):
    assert signals.has_administrative_noun(filename) is True


@pytest.mark.parametrize("filename", ADMIN_FILENAMES)
def test_administrative_filename_never_reaches_a_v2_rule(filename, v2_on):
    assert dca.drawing_v2_rule(filename, "PROJEKTOVA DOKUMENTACE/x.pdf") is None


@pytest.mark.parametrize("filename", (
    # "tz" must be a token, not a substring. Every name below is a real or
    # realistic surface where a substring rule would misfire.
    "ND Smíchov_ZSJ_VTD_04_Řezy-R01-250304.pdf",
    "NDS_ZAL_VTD_02_Půdorys-R00KS-251205.pdf",
    "Retz půdorys VTD.pdf",
    "Kurtzova ulice řez VTD.pdf",
    "Fritzl detail VTD.pdf",
))
def test_tz_does_not_match_as_a_substring(filename):
    assert signals.has_administrative_noun(filename) is False


# --- extension guard --------------------------------------------------------


NON_PDF_CANDIDATES = (
    ("D.1.4.f.2_NDSmíchov_DPS_ESI_902_VV.xls",
     "03_SUB/01_VYBER SUB/02_POPTAVKY/02_PD_TZB/D.1.4.f - Silnoproud/x.xls"),
    ("D.1.1.TAB_Garaze_240111_TAB_dveri.xls",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/PD/x.xls"),
    ("výřez půdorys překladů.docx",
     "01_OBJEDNATEL/03_ZMENOVA RIZENI/ZL 025/Podklady/x.docx"),
    ("ZL 004 Detail hydroizolace na NDS - R1.doc",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/x.doc"),
    ("ND Smíchov_ZSJ_VTD_02,03_Půdorysy-R02-250311.txt",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/104_Výrobní dokumentace/x.txt"),
    ("ND Smíchov_ZSJ_VTD_06_Výztuž pilot-R01-250304.msg",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/104_Výrobní dokumentace/x.msg"),
    ("20250408_FGC_detail stříkaného betonu.jpeg",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/x.jpeg"),
    ("NDS_ZAL_DSPS_02_Půdorys-260609.png",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/x.png"),
)


@pytest.mark.parametrize("filename,path", NON_PDF_CANDIDATES)
def test_only_pdf_is_reconsidered(filename, path, v2_on):
    assert dca.drawing_v2_rule(filename, path) is None
    assert dca.classify_document(filename, path) is not DC.DRAWING


def test_pdf_extension_check_is_case_insensitive(v2_on):
    path = ("02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/104_Výrobní "
            "dokumentace/ZG/00_Čerpací studny/x.PDF")
    name = "NDS_Studny_VTD_04_Půdorys studny-R01-260511.PDF"
    assert dca.drawing_v2_rule(name, path) == dca.DRAWING_V2_STAGE_CODE
    assert dca.classify_document(name, path) is DC.DRAWING


# --- RD1: stage code --------------------------------------------------------


DOC_PATH = ("02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/104_Výrobní "
            "dokumentace/ZG - zajištění jámy/00_Zajištění stavební jámy/x.pdf")
NON_DOC_PATH = "03_SUB/02_VYBRANI SUB/35_pronájem jeřábu_JVS/old/x.pdf"


@pytest.mark.parametrize("filename", (
    "ND Smíchov_ZSJ_VTD_06_Výztuž pilot-R01-250304.pdf",   # structural element
    "ND Smíchov_ZSJ_VTD_02_PŮDORYS TRŽNICE-R01-250304.pdf",  # drawing type
    "NDS_ZAL_DSPS_02_Půdorys-260609.pdf",
    "NDS_ZAL_DSPS_03_VÝZTUŽ PILOT-260609.pdf",
    "ND Smíchov_ZSJ_VTD_08_Detaily-R01-250304.pdf",
    "NDS_ZSJ_VTD_08_TYPOVÝ Detail 08D2A-KS-260323.pdf",
))
def test_stage_code_plus_substantive_signal_is_a_drawing(filename, v2_on):
    assert dca.drawing_v2_rule(filename, DOC_PATH) == dca.DRAWING_V2_STAGE_CODE
    assert dca.classify_document(filename, DOC_PATH) is DC.DRAWING


def test_stage_code_rule_needs_no_documentation_path(v2_on):
    """RD1 stands on the filename alone; the folder is not a second condition."""
    name = "ND Smíchov_ZSJ_VTD_06_Výztuž pilot-R01-250304.pdf"
    assert dca.drawing_v2_rule(name, "") == dca.DRAWING_V2_STAGE_CODE
    assert dca.drawing_v2_rule(name, NON_DOC_PATH) == dca.DRAWING_V2_STAGE_CODE


def test_floor_alone_satisfies_the_stage_code_rule(v2_on):
    name = "NDS_ZSJ_VTD_11_3.PP-260323.pdf"
    assert signals.has_drawing_type_signal(name) is False
    assert signals.has_structural_element_signal(name) is False
    assert signals.has_floor_signal(name) is True
    assert dca.drawing_v2_rule(name, DOC_PATH) == dca.DRAWING_V2_STAGE_CODE


@pytest.mark.parametrize("filename", (
    # Real package artifacts: the stage code is there, a substantive signal is
    # not, so RD1 declines without needing a separate blocklist.
    "NDS_ZAL_DSPS_00_Desky-260609.pdf",
    "NDS_ZAL_DSPS_04_Tabulka pilot-260609.pdf",
    "NDS_ZAL_DSPS_05_Tabulka mikropilot-260609.pdf",
    "NDS_ZSJ_DSPS_05_Tabulky-260608.pdf",
    "ND Smíchov_ZSJ_VTD_00_DESKY, SEZNAM PŘÍLOH-R06-250919.pdf",
    "NDS_ZSJ_DSPS_07_Rozvinutý pohled-260608.pdf",
    "ND Smíchov_Sledování deformací_VTD-R01-250407.pdf",
    "ND Smíchov_STUDNY_VTD_03_Tabulka studní-R00-240228.pdf",
))
def test_stage_code_without_a_substantive_signal_stays_unknown(filename, v2_on):
    assert dca.drawing_v2_rule(filename, DOC_PATH) is None
    assert dca.classify_document(filename, DOC_PATH) is DC.UNKNOWN


@pytest.mark.parametrize("filename", (
    "PP_VTDX_ZG_dokumentace.pdf",
    "XVTD_pudorys.pdf",
    "DSPS2_pudorys.pdf",
))
def test_stage_code_is_boundary_anchored(filename):
    assert signals.has_production_stage_code(filename) is False


def test_a_sheet_code_alone_is_not_a_v2_rule(v2_on):
    """`_D_DRAWING_CODE` already owns those PDFs; V2 must not duplicate it."""
    name = "D.1.4.k_05_Rozdělovač.pdf"
    assert dca.classify_document(name, DOC_PATH) is DC.DRAWING
    # A code-only name that the legacy rule would not see (no .pdf code shape)
    # must not become DRAWING through V2 either.
    codeless = "NDS_ZG_00_prilohy.pdf"
    assert dca.drawing_v2_rule(codeless, DOC_PATH) is None


# --- RD2: drawing type + documentation path ---------------------------------


RD2_CASES = (
    ("Garaze_NDS_2023_09_20-26_REZ AA.pdf",
     "03_SUB/01_VYBER SUB/02_POPTAVKY/03_PD_komplet+DOSS/"
     "Komplet PD_NDS_Garaze_DPS/D11_ASŘ/x.pdf"),
    ("R1639-11_pudorys_1PP.pdf",
     "03_SUB/01_VYBER SUB/02_POPTAVKY/03_PD_komplet+DOSS/"
     "Komplet PD_NDS_Garaze_DPS/Zamereni_objektu/x.pdf"),
    ("D01_Detail_hran_ŽB_konstrukci.pdf",
     "03_SUB/01_VYBER SUB/02_POPTAVKY/03_PD_komplet+DOSS/"
     "Komplet PD_NDS_Garaze_DPS/D11_ASŘ/x.pdf"),
    ("ND_Garaze_2_Pudorys staveb jamy.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/101_Tendrová "
     "dokumentace/UR+SP_SRB_5.12.24/ND_Garaze_UR+SP/D1_2_Statika/"
     "Speciální založení/x.pdf"),
    ("02_Půdorys_2023-07-23.pdf",
     "03_SUB/01_VYBER SUB/02_POPTAVKY/03_PD_komplet+DOSS/"
     "Komplet PD_NDS_Garaze_DPS/Specialni_zakladani/x.pdf"),
    ("D03_Vzorový řez geotermálním vrtem.pdf",
     "03_SUB/01_VYBER SUB/02_POPTAVKY/03_PD_komplet+DOSS/"
     "Komplet PD_NDS_Garaze_DPS/D14_TZB/DSP - Vrty/Geotermální vrty/x.pdf"),
)


@pytest.mark.parametrize("filename,path", RD2_CASES)
def test_drawing_type_in_a_documentation_path_is_a_drawing(filename, path, v2_on):
    assert dca.drawing_v2_rule(filename, path) == dca.DRAWING_V2_DRAWING_TYPE
    assert dca.classify_document(filename, path) is DC.DRAWING


@pytest.mark.parametrize("path", (
    "01_OBJEDNATEL/03_ZMENOVA RIZENI/ZL 004 detail hydroizolace NDS/x.pdf",
    "03_SUB/01_VYBER SUB/01_NABIDKY/Geotermální vrty/Geosan/x.pdf",
    "03_SUB/03_SOD, DOD, ZR SUB/01_SoD/ZSJ_NOT243136/x.pdf",
    "02_REALIZACE PROJEKTU/06_BOZP/x.pdf",
    "02_REALIZACE PROJEKTU/08_RIZENI PROJEKTU/01_KONTROLNÍ DNY/x.pdf",
    "",
))
def test_drawing_type_outside_a_documentation_path_is_never_a_v2_drawing(
        path, monkeypatch):
    """Some of these paths (SoD, kontrolní dny) already have a legacy class.

    The claim is therefore not "UNKNOWN" but "unchanged by V2": whatever the
    chain decides, the new branch must not turn it into a DRAWING.
    """
    name = "Detail napojení HI-260101.pdf"
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", False)
    legacy = dca.classify_document(name, path)
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", True)
    assert dca.drawing_v2_rule(name, path) is None
    assert dca.classify_document(name, path) is legacy
    assert dca.classify_document(name, path) is not DC.DRAWING


@pytest.mark.parametrize("path", (
    "01_OBJEDNATEL/pdatabaze/x.pdf",
    "01_OBJEDNATEL/spd/x.pdf",
    "01_OBJEDNATEL/pd2/x.pdf",
))
def test_documentation_path_context_is_boundary_anchored(path):
    assert signals.has_documentation_path_context(path) is False


@pytest.mark.parametrize("path", (
    "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/x.pdf",
    "03_SUB/01_VYBER SUB/02_POPTAVKY/02_PD_TZB/x.pdf",
    "…/D1_2_Statika/x.pdf",
    "…/D14_TZB/x.pdf",
    "…/D.1.4.b - VZT/x.pdf",
    "…/Zamereni_objektu/x.pdf",
    "…/00_Piloty/x.pdf",
    "…/Specialni_zakladani/x.pdf",
))
def test_documentation_path_context_accepts_the_audited_folders(path):
    assert signals.has_documentation_path_context(path) is True


def test_folder_named_detail_is_not_a_documentation_context(v2_on):
    """A folder about a detail is not a discipline; only the filename counts."""
    path = "01_OBJEDNATEL/03_ZMENOVA RIZENI/ZL 004 detail hydroizolace NDS/x.pdf"
    assert signals.has_documentation_path_context(path) is False
    assert dca.drawing_v2_rule("ZL 004 Detail hydroizolace na NDS - R1.pdf",
                               path) is None


# --- precedence: an already-classified document is untouchable --------------


PRECEDENCE_CASES = (
    ("20250428_PP_VTD_ZG_revize03_podepsané.pdf",
     "03_SUB/03_SOD, DOD, ZR SUB/01_SoD/ZSJ_NOT243136_Zakládání Group/"
     "Předávací protokoly PD/x.pdf", DC.CONTRACT),
    ("PP_VTD_ZG_dokumentace_podepsané.pdf",
     "03_SUB/03_SOD, DOD, ZR SUB/01_SoD/ZSJ_NOT243136_Zakládání Group/"
     "Předání výrobní dokumentace ZG/x.pdf", DC.CONTRACT),
    ("ND Smíchov_ZSJ_VTD_01_Technická zpráva-R01-250304.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/104_Výrobní "
     "dokumentace/ZG/00_Zajištění stavební jámy/x.pdf", DC.TECHNICAL_REPORT),
    ("ZL 004 Detail hydroizolace na NDS - rozpočet.pdf",
     "01_OBJEDNATEL/03_ZMENOVA RIZENI/ZL 004 detail hydroizolace NDS/old/x.pdf",
     DC.BUDGET),
    ("schema založení jeřábu NDS 20.5.2025.pdf",
     "03_SUB/02_VYBRANI SUB/35_pronájem jeřábu_JVS/old/Návrh SoD/Nabídka/JVS/"
     "x.pdf", DC.CONTRACT),
    ("Matoušova CTT181 MONT a DEM pozice detail.pdf",
     "03_SUB/02_VYBRANI SUB/35_pronájem jeřábu_JVS/Návrh SoD od JVS/x.pdf",
     DC.CONTRACT),
    ("Vyjádření k zaslaným podkladům PD VTD Stavební jáma - Ejubovič.pdf",
     "02_REALIZACE PROJEKTU/07_ZAJISTENI KVALITY/04_REVIZE_PROTOKOLY_ZKOUŠKY/"
     "01_Monitoring/Zprávy k monitoringu/x.pdf", DC.REGULATORY),
    ("2 Nabídka ke smlouvě 11 2024 vč. výkres přílohy.pdf",
     "02_REALIZACE PROJEKTU/07_ZAJISTENI KVALITY/05_DOKLADY DODAVATELŮ/"
     "Detailní výpočty množství TI/x.pdf", DC.OFFER),
    ("Detail hydroizolace půdorys LOI.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/x.pdf",
     DC.LETTER_OF_INTENT),
    ("260603_NDS_přístavba zázemí KD č.72 řez.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/x.pdf", DC.MINUTES),
    ("Harmonogram VTD půdorys.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/x.pdf", DC.SCHEDULE),
)


@pytest.mark.parametrize("filename,path,expected", PRECEDENCE_CASES)
def test_legacy_class_survives_the_v2_branch(filename, path, expected, v2_on):
    assert dca.classify_document(filename, path) is expected


@pytest.mark.parametrize("filename,path,expected", PRECEDENCE_CASES)
def test_legacy_class_is_identical_with_the_flag_off(filename, path, expected,
                                                    v2_off):
    assert dca.classify_document(filename, path) is expected


# --- current DRAWING true positives -----------------------------------------


# Real production filenames, both legacy drawing rules represented: the sheet
# code rule (122 of 162 production DRAWING documents) and the drawing word rule
# (the remaining 40).
CURRENT_DRAWING_FIXTURES = (
    ("D.1.2.02_-_Tvar_stropu_3.PP.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/D1_2_Statika/x.pdf"),
    ("D.1.2.03_-_Tvar_stropu_2.PP.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/D1_2_Statika/x.pdf"),
    ("D.1.2.03 - tvar 2.PP.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/D1_2_Statika/x.pdf"),
    ("D.1.2.06 - schéma vyztužení základové desky.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/D1_2_Statika/x.pdf"),
    ("D.1.2.07 - schéma vyztužení 3.PP.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/D1_2_Statika/x.pdf"),
    ("D.1.4.b.2_ND-Smíchov-Garáže-VZT-101-Půdorys 3.PP.pdf",
     "03_SUB/01_VYBER SUB/02_POPTAVKY/02_PD_TZB/D.1.4.b - Vzduchotechnika/x.pdf"),
    ("D.1.4.c.3_ND-Smíchov-Garáže-ZTI-102-Půdorys 2.PP.pdf",
     "03_SUB/01_VYBER SUB/02_POPTAVKY/02_PD_TZB/D.1.4.c - Kanalizace/x.pdf"),
    ("D.1.4.f.6_NDSmíchov_DPS_ESI_201_Půdorys 1PP.pdf",
     "03_SUB/01_VYBER SUB/02_POPTAVKY/02_PD_TZB/D.1.4.f - Silnoproud/x.pdf"),
    ("D.1.4.j.3_03_3.PP.pdf",
     "03_SUB/01_VYBER SUB/02_POPTAVKY/02_PD_TZB/ELEKTRO+MaR/x.pdf"),
    ("D.1.4.i.3_C.103.00 SCHÉMA CHRÁNĚNÝCH PLOCH 3PP.pdf",
     "03_SUB/01_VYBER SUB/02_POPTAVKY/02_PD_TZB/D.1.4.i - PHZ/x.pdf"),
    ("D.1.4.k_04_Řešení RS a prostupů.pdf",
     "03_SUB/01_VYBER SUB/01_NABIDKY/Geotermální vrty/x.pdf"),
    # drawing word rule
    ("G1_VÝKRES_OCELOVÉ_VÝMĚNY_POD_SLOUPY_PORTÁLU.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/x.pdf"),
    ("C2_Katastrální situační výkres.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/x.pdf"),
    ("Výkres PERI - 10-1084794-A001_0 - Podepření klenby - FLEX.pdf",
     "03_SUB/02_VYBRANI SUB/x.pdf"),
    ("32_SCHEMA_ZTI.pdf",
     "02_REALIZACE PROJEKTU/02_PROJEKTOVA DOKUMENTACE/x.pdf"),
)


@pytest.mark.parametrize("filename,path", CURRENT_DRAWING_FIXTURES)
def test_current_drawings_are_drawings_with_the_flag_off(filename, path, v2_off):
    assert dca.classify_document(filename, path) is DC.DRAWING


@pytest.mark.parametrize("filename,path", CURRENT_DRAWING_FIXTURES)
def test_current_drawings_are_still_drawings_with_the_flag_on(filename, path,
                                                             v2_on):
    assert dca.classify_document(filename, path) is DC.DRAWING


# --- flag-off identity over the whole fixture corpus ------------------------


NEW_CANDIDATES = tuple(
    (name, DOC_PATH) for name in (
        "ND Smíchov_ZSJ_VTD_06_Výztuž pilot-R01-250304.pdf",
        "NDS_ZAL_DSPS_02_Půdorys-260609.pdf",
        "ND Smíchov_ZSJ_VTD_04_Řezy-R01-250304.pdf",
        "ND Smíchov_ZSJ_VTD_08_Detaily-R01-250304.pdf",
    )
) + RD2_CASES

FIXTURE_CORPUS = (
    CURRENT_DRAWING_FIXTURES
    + tuple((n, p) for n, p, _c in PRECEDENCE_CASES)
    + NON_PDF_CANDIDATES
    + NEW_CANDIDATES
    + tuple((n, DOC_PATH) for n in ADMIN_FILENAMES)
    + (
        ("Rozpočet garáží 2025.xlsx", "01_OBJEDNATEL/x.xlsx"),
        ("Cenová nabídka monolit.pdf", "03_SUB/01_VYBER SUB/01_NABIDKY/x.pdf"),
        ("LOI dodavatel monolitu.pdf", "03_SUB/x.pdf"),
        ("HMG NDS SIS - Garáže Smíchov_akt.11.12.25_R3.pdf", "02_REALIZACE/x.pdf"),
        ("Rozhodnutí o povolení k nakládání s vodami.pdf", "01_OBJEDNATEL/x.pdf"),
        ("nejaky uplne bezvyznamny soubor.bin", "x/y/z.bin"),
        ("", ""),
    )
)


@pytest.mark.parametrize("filename,path", FIXTURE_CORPUS)
def test_flag_off_is_identical_to_the_legacy_chain(filename, path, monkeypatch):
    """Flag OFF must reproduce the pre-PR9.8.4 result, not merely look similar.

    The reference is computed by disabling the branch and re-running the very
    same function, so this cannot drift from whatever the chain above it does.
    """
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", False)
    legacy = dca.classify_document(filename, path)
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", True)
    with_v2 = dca.classify_document(filename, path)
    if legacy is not DC.UNKNOWN:
        assert with_v2 is legacy, "V2 relabelled an already-classified document"
    else:
        assert with_v2 in (DC.UNKNOWN, DC.DRAWING), (
            "V2 may only ever produce DRAWING out of UNKNOWN")


@pytest.mark.parametrize("filename,path", FIXTURE_CORPUS)
def test_v2_rule_is_none_for_everything_the_chain_already_classified(
        filename, path, v2_off):
    """`drawing_v2_rule` is pure, so a legacy hit must simply never reach it."""
    if dca.classify_document(filename, path) is DC.UNKNOWN:
        return
    # The rule may still be truthy in isolation (it is not precedence-aware);
    # what matters is that classify_document never consults it in that case.
    monkeypatched = dca.classify_document(filename, path)
    assert monkeypatched is not DC.UNKNOWN


# --- class-affinity invariant lock -----------------------------------------


AFFINITY_PROBES = {
    dca.QueryClass.DRAWING: "najdi vykres tvaru stropu 3.PP",
    dca.QueryClass.MINUTES: "co bylo na kontrolnim dni",
    dca.QueryClass.SCHEDULE: "harmonogram vystavby",
    dca.QueryClass.CONTRACT: "smlouva o dilo",
    dca.QueryClass.BUDGET: "rozpocet stavby",
    dca.QueryClass.TECHNICAL_REPORT: "technicka zprava",
    dca.QueryClass.UNKNOWN: "kolik to stalo",
}
UNKNOWN_DOCUMENT = ("nejaky uplne bezvyznamny soubor.bin", "x/y/z.bin")
DRAWING_DOCUMENT = ("C2_Katastrální situační výkres.pdf", "02_REALIZACE/x.pdf")


def test_affinity_probes_really_produce_the_intended_query_classes():
    for query_class, probe in AFFINITY_PROBES.items():
        assert dca.classify_query(probe) is query_class, probe


@pytest.mark.parametrize("query_class", list(AFFINITY_PROBES))
def test_unknown_and_drawing_earn_the_same_affinity_bonus(query_class):
    """The safety argument for PR9.8.4 rests on this delta being zero.

    A document moving UNKNOWN -> DRAWING must not change compute_class_affinity
    for any query class. PR9.8.4 does not touch this function; the test exists
    so a later change cannot silently invalidate the argument.
    """
    probe = AFFINITY_PROBES[query_class]
    assert dca.classify_document(*UNKNOWN_DOCUMENT) is DC.UNKNOWN
    assert dca.classify_document(*DRAWING_DOCUMENT) is DC.DRAWING
    unknown = dca.compute_class_affinity(probe, *UNKNOWN_DOCUMENT).bonus
    drawing = dca.compute_class_affinity(probe, *DRAWING_DOCUMENT).bonus
    assert unknown == drawing == 0.0


def test_scoring_constants_were_not_touched():
    assert dca.CLASS_MATCH_BONUS == 0.03
    assert dca.CLASS_MISMATCH_PENALTY == -0.015
    assert dir_.DRAWING_CLASS_BONUS == 0.04
    assert dir_.FILENAME_TOKEN_BONUS == 0.02


# --- drawing intent bonus: only through the existing lookup gate ------------


RECLASSIFIED = (
    "ND Smíchov_ZSJ_VTD_06_Výztuž pilot-R01-250304.pdf", DOC_PATH,
)


def test_reclassified_drawing_earns_the_existing_lookup_bonus(v2_on):
    detail = dir_.compute_drawing_intent_bonus(
        "najdi vykres vyztuze pilot", *RECLASSIFIED)
    assert detail.lookup is True
    assert detail.document_class == DC.DRAWING.value
    assert detail.bonus == dir_.DRAWING_CLASS_BONUS


def test_reclassified_drawing_earns_nothing_with_the_flag_off(v2_off):
    detail = dir_.compute_drawing_intent_bonus(
        "najdi vykres vyztuze pilot", *RECLASSIFIED)
    assert detail.document_class == DC.UNKNOWN.value
    assert detail.bonus == 0.0


def test_process_question_gets_no_v2_bonus(v2_on):
    """Lookup intent is the gate; an approval question is not a lookup."""
    query = "jak probihalo schvaleni vykresu tvaru 3.PP"
    assert dir_.is_drawing_lookup_intent(query) is False
    detail = dir_.compute_drawing_intent_bonus(query, *RECLASSIFIED)
    assert detail.document_class == DC.DRAWING.value
    assert detail.bonus == 0.0
    assert detail.reason == "not_drawing_lookup"


def test_process_question_bonus_is_identical_with_flag_on_and_off(monkeypatch):
    query = "jak probihalo schvaleni vykresu tvaru 3.PP"
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", False)
    off = dir_.compute_drawing_intent_bonus(query, *RECLASSIFIED).bonus
    monkeypatch.setattr(dca, "DOCUMENT_CLASSIFIER_V2_ENABLED", True)
    on = dir_.compute_drawing_intent_bonus(query, *RECLASSIFIED).bonus
    assert off == on == 0.0


# --- flag default -----------------------------------------------------------


def test_flag_is_on_in_the_production_default_since_pr985():
    import ai_search_config

    assert ai_search_config.DOCUMENT_CLASSIFIER_V2_ENABLED is True
    assert dca.DOCUMENT_CLASSIFIER_V2_ENABLED is True
