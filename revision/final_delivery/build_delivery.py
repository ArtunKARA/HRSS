"""Build the unified EffiTrack final delivery package and checked Word checklist.

Strictly read-only on all pre-existing repo folders and on the original Word checklist
in Downloads. Writes ONLY inside `revision/final_delivery/` plus the two requested
delivery copies in `C:\\Users\\CODEIDENT1\\Downloads\\`.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
REVISION_DIR = HERE.parent
REPO_ROOT = REVISION_DIR.parent
DOWNLOADS = Path(r"C:\Users\CODEIDENT1\Downloads")

ORIG_DOCX = DOWNLOADS / "EffiTrack_CodePart_Revizyon_Checklist.docx"
CHECKED_DOCX_NAME = "EffiTrack_CodePart_Revizyon_Checklist_Tamamlanan.docx"
CHECKED_DOCX_LOCAL = HERE / "01_Checklist" / CHECKED_DOCX_NAME
CHECKED_DOCX_DOWNLOADS = DOWNLOADS / CHECKED_DOCX_NAME
FINAL_ZIP_NAME = "EffiTrack_Nihai_Teknik_Teslim_20261224.zip"
FINAL_ZIP_PATH = DOWNLOADS / FINAL_ZIP_NAME
ZIP_ROOT_PREFIX = "EffiTrack_Nihai_Teknik_Teslim_20261224"

# Exact 5 external-source partial items left UNCHECKED (no assumptions):
# 1.2 = Gorev_02, 4.1 = Gorev_16, 4.2 = Gorev_17, 6.1 = Gorev_26, 8.1 = Gorev_35
PARTIAL_TAGS = {"Gorev_02", "Gorev_16", "Gorev_17", "Gorev_26", "Gorev_35"}
ALL_TAGS = {f"Gorev_{i:02d}" for i in range(1, 40)}
COMPLETED_TAGS = ALL_TAGS - PARTIAL_TAGS


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_checked_docx() -> dict:
    """Create a valid OOXML copy of the original checklist with 34/39 checkboxes checked."""
    assert ORIG_DOCX.exists(), f"Original DOCX not found: {ORIG_DOCX}"
    orig_sha_before = sha256_file(ORIG_DOCX)
    CHECKED_DOCX_LOCAL.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(ORIG_DOCX, "r") as zin:
        doc_xml = zin.read("word/document.xml").decode("utf-8")
        members = [(info, zin.read(info.filename)) for info in zin.infolist()]

    # Match each <w:sdt>...</w:sdt> block cleanly (non-greedy; checkboxes are not nested)
    sdt_pattern = re.compile(r"<w:sdt>.*?</w:sdt>", flags=re.DOTALL)
    checked_count = 0
    unchecked_count = 0
    seen_tags: List[str] = []

    def _replace_sdt(match: re.Match) -> str:
        nonlocal checked_count, unchecked_count
        block = match.group(0)
        tag_m = re.search(r'<w:tag w:val="(Gorev_\d\d)"/>', block)
        if not tag_m:
            return block
        tag = tag_m.group(1)
        seen_tags.append(tag)
        if tag in PARTIAL_TAGS:
            unchecked_count += 1
            # Ensure explicitly unchecked
            assert '<w14:checked w14:val="0"/>' in block
            assert "<w:t>\u2610</w:t>" in block
            return block
        assert tag in COMPLETED_TAGS, f"Unexpected tag: {tag}"
        checked_count += 1
        updated = block.replace('<w14:checked w14:val="0"/>', '<w14:checked w14:val="1"/>', 1)
        updated = updated.replace(
            '<w14:checkedState w14:val="2612" w14:font="MS Gothic"/>',
            '<w14:checkedState w14:val="2611" w14:font="MS Gothic"/>',
            1,
        )
        updated = updated.replace("<w:t>\u2610</w:t>", "<w:t>\u2611</w:t>", 1)
        assert '<w14:checked w14:val="1"/>' in updated and "<w:t>\u2611</w:t>" in updated
        return updated

    new_xml = sdt_pattern.sub(_replace_sdt, doc_xml)
    assert set(seen_tags) == ALL_TAGS and len(seen_tags) == 39, f"Expected 39 tags, got {len(seen_tags)}"
    assert checked_count == 34 and unchecked_count == 5, f"Got checked={checked_count}, unchecked={unchecked_count}"

    # Append concise Turkish status note right before <w:sectPr
    note_para = (
        '<w:p>'
        '<w:pPr><w:spacing w:before="160" w:after="80"/><w:jc w:val="both"/><w:rPr><w:szCs w:val="22"/></w:rPr></w:pPr>'
        '<w:r><w:rPr><w:b/><w:szCs w:val="22"/></w:rPr>'
        '<w:t xml:space="preserve">G\u00fcncel Teslim Durumu (24.12.2026): </w:t></w:r>'
        '<w:r><w:rPr><w:szCs w:val="22"/></w:rPr>'
        '<w:t xml:space="preserve">'
        '39 g\u00f6revden 34\u2019\u00fc teknik olarak tamamlanm\u0131\u015f ve i\u015faretlenmi\u015ftir (\u2611); '
        'Madde 4.4 kapsam\u0131nda DGOT, Kantil TabDDPM ve Diffusion-TS pilotlar\u0131, RTX 5070 \u00fczerinde t\u00fcrevlenebilir fizik kayb\u0131, '
        '3 tohumlu kararl\u0131l\u0131k analizi ve yaln\u0131zca do\u011frulama verisiyle se\u00e7ilen guard0.8 entegrasyonu tamamlan\u0131p ba\u011f\u0131ms\u0131z verify.py ile do\u011frulanm\u0131\u015ft\u0131r. '
        'Kalan 5 madde (1.2 etiket kayna\u011f\u0131 tutana\u011f\u0131, 4.1 ve 4.2 kalibre ak\u0131m/elektriksel tolerans kan\u0131t\u0131, '
        '6.1 ilk 0,2/0,8 e\u015fik kalibrasyon kayd\u0131, 8.1 resm\u00ee Almanca bant s\u00f6zl\u00fc\u011f\u00fc) d\u0131\u015f veri sa\u011flay\u0131c\u0131 veya ar\u015fiv d\u0131\u015f\u0131 birincil kan\u0131t gerektirdi\u011finden '
        'yukar\u0131daki varsay\u0131m yasa\u011f\u0131 gere\u011fi K\u0131smi (\u2610) b\u0131rak\u0131lm\u0131\u015ft\u0131r. Ayr\u0131nt\u0131l\u0131 kan\u0131t e\u015fle\u015ftirmesi i\u00e7in bkz. 01_Checklist/checklist_final.md.'
        '</w:t></w:r></w:p>'
    )
    sect_idx = new_xml.rfind("<w:sectPr")
    assert sect_idx != -1, "Could not locate <w:sectPr in word/document.xml"
    new_xml = new_xml[:sect_idx] + note_para + new_xml[sect_idx:]

    # Validate XML strictly before writing
    parsed_root = ET.fromstring(new_xml.encode("utf-8"))
    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    W14 = "{http://schemas.microsoft.com/office/word/2010/wordml}"
    c_val1 = sum(1 for el in parsed_root.iter(f"{W14}checked") if el.attrib.get(f"{W14}val") == "1")
    c_val0 = sum(1 for el in parsed_root.iter(f"{W14}checked") if el.attrib.get(f"{W14}val") == "0")
    assert c_val1 == 34 and c_val0 == 5, f"XML verification failed: val1={c_val1}, val0={c_val0}"
    all_text = "".join(t.text or "" for t in parsed_root.iter(f"{W}t"))
    assert all_text.count("\u2611") == 35 and all_text.count("\u2610") == 6  # 34+1 in note, 5+1 in note

    with zipfile.ZipFile(CHECKED_DOCX_LOCAL, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info, data in members:
            if info.filename == "word/document.xml":
                zout.writestr(info, new_xml.encode("utf-8"))
            else:
                zout.writestr(info, data)

    # Verify newly written ZIP/OOXML parses cleanly
    with zipfile.ZipFile(CHECKED_DOCX_LOCAL, "r") as zchk:
        assert zchk.testzip() is None
        ET.fromstring(zchk.read("word/document.xml"))

    shutil.copy2(CHECKED_DOCX_LOCAL, CHECKED_DOCX_DOWNLOADS)
    assert sha256_file(ORIG_DOCX) == orig_sha_before, "Original DOCX SHA-256 changed!"
    assert sha256_file(CHECKED_DOCX_LOCAL) == sha256_file(CHECKED_DOCX_DOWNLOADS)

    return {
        "orig_sha256": orig_sha_before,
        "checked_sha256": sha256_file(CHECKED_DOCX_LOCAL),
        "checked_items": 34,
        "partial_items": 5,
        "partial_tags": sorted(PARTIAL_TAGS),
    }


def copy_curated_files() -> List[Tuple[str, str]]:
    """Copy curated deliverables from preserved revision folders into revision/final_delivery/."""
    copies: List[Tuple[Path, Path]] = [
        # 01_Checklist
        (REVISION_DIR / "checklist/paper_notes.md", HERE / "01_Checklist/paper_notes.md"),
        # 02_Baseline_ve_Protokol
        (REVISION_DIR / "checklist/tables/comparison.csv", HERE / "02_Baseline_ve_Protokol/comparison.csv"),
        (REVISION_DIR / "checklist/tables/all_folds.csv", HERE / "02_Baseline_ve_Protokol/all_folds.csv"),
        (REVISION_DIR / "checklist/audit/p0.csv", HERE / "02_Baseline_ve_Protokol/p0.csv"),
        (REVISION_DIR / "checklist/audit/table3.csv", HERE / "02_Baseline_ve_Protokol/table3.csv"),
        (REVISION_DIR / "checklist/audit/isolation.csv", HERE / "02_Baseline_ve_Protokol/isolation.csv"),
        (REVISION_DIR / "checklist/audit/workload.csv", HERE / "02_Baseline_ve_Protokol/workload.csv"),
        (REVISION_DIR / "checklist/audit/intervals.csv", HERE / "02_Baseline_ve_Protokol/intervals.csv"),
        (REVISION_DIR / "checklist/publication/table8.csv", HERE / "02_Baseline_ve_Protokol/table8.csv"),
        (REVISION_DIR / "checklist/publication/table16.csv", HERE / "02_Baseline_ve_Protokol/table16.csv"),
        (REVISION_DIR / "checklist/methods.md", HERE / "02_Baseline_ve_Protokol/methods.md"),
        # 03_Kafka_Spark_Yuk_Testi
        (REVISION_DIR / "checklist/probe4/summary.csv", HERE / "03_Kafka_Spark_Yuk_Testi/summary.csv"),
        # 04_Difuzyon_ve_Fizik_Kaybi
        (REVISION_DIR / "physics_loss/README.md", HERE / "04_Difuzyon_ve_Fizik_Kaybi/README.md"),
        (REVISION_DIR / "physics_loss/METHODS.md", HERE / "04_Difuzyon_ve_Fizik_Kaybi/METHODS.md"),
        (REVISION_DIR / "physics_loss/manuscript.md", HERE / "04_Difuzyon_ve_Fizik_Kaybi/manuscript.md"),
        (REVISION_DIR / "physics_loss/protocol.md", HERE / "04_Difuzyon_ve_Fizik_Kaybi/protocol.md"),
        (REVISION_DIR / "physics_loss/verification/verify_report.json", HERE / "04_Difuzyon_ve_Fizik_Kaybi/verification/verify_report.json"),
        (REVISION_DIR / "diffusion/README.md", HERE / "04_Difuzyon_ve_Fizik_Kaybi/onceki_turlar/diffusion_README.md"),
        (REVISION_DIR / "physics/README.md", HERE / "04_Difuzyon_ve_Fizik_Kaybi/onceki_turlar/physics_README.md"),
        (REVISION_DIR / "physics/manuscript.md", HERE / "04_Difuzyon_ve_Fizik_Kaybi/onceki_turlar/physics_manuscript.md"),
        # 05_Grafikler (additional comparison figures)
        (REVISION_DIR / "results/comparison.pdf", HERE / "05_Grafikler/baseline_comparison.pdf"),
        (REVISION_DIR / "results/comparison.png", HERE / "05_Grafikler/baseline_comparison.png"),
        (REVISION_DIR / "regression/verified/comparison.pdf", HERE / "05_Grafikler/regression_comparison.pdf"),
        (REVISION_DIR / "regression/verified/comparison.png", HERE / "05_Grafikler/regression_comparison.png"),
        (REVISION_DIR / "rails/verified/rails.pdf", HERE / "05_Grafikler/rails_comparison.pdf"),
        (REVISION_DIR / "rails/verified/rails.png", HERE / "05_Grafikler/rails_comparison.png"),
        # 06_Hakem_Yanitlari_ve_Makale_Metinleri
        (REVISION_DIR / "RESPONSE.md", HERE / "06_Hakem_Yanitlari_ve_Makale_Metinleri/RESPONSE.md"),
        (REVISION_DIR / "checklist/methods.md", HERE / "06_Hakem_Yanitlari_ve_Makale_Metinleri/checklist_methods.md"),
        (REVISION_DIR / "checklist/paper_notes.md", HERE / "06_Hakem_Yanitlari_ve_Makale_Metinleri/checklist_paper_notes.md"),
        (REVISION_DIR / "evidence/reviewer3.md", HERE / "06_Hakem_Yanitlari_ve_Makale_Metinleri/evidence_reviewer3.md"),
        (REVISION_DIR / "evidence/provider.md", HERE / "06_Hakem_Yanitlari_ve_Makale_Metinleri/evidence_provider.md"),
        (REVISION_DIR / "sensitivity/manuscript.md", HERE / "06_Hakem_Yanitlari_ve_Makale_Metinleri/sensitivity_manuscript.md"),
        (REVISION_DIR / "dual/manuscript.md", HERE / "06_Hakem_Yanitlari_ve_Makale_Metinleri/dual_manuscript.md"),
        (REVISION_DIR / "physics_loss/manuscript.md", HERE / "06_Hakem_Yanitlari_ve_Makale_Metinleri/physics_loss_manuscript.md"),
    ]

    # Add tables/table1..4.{csv,md,tex}
    for tbl in sorted((REVISION_DIR / "physics_loss/tables").glob("table*.*")):
        copies.append((tbl, HERE / "04_Difuzyon_ve_Fizik_Kaybi/tables" / tbl.name))

    # Add key physics_loss reports
    for rep_name in (
        "selected_policies.json",
        "cascade_summary.csv",
        "standalone_summary.csv",
        "quality_summary.csv",
        "standalone_bootstrap.csv",
        "cascade_bootstrap.csv",
    ):
        copies.append((
            REVISION_DIR / "physics_loss/reports" / rep_name,
            HERE / "04_Difuzyon_ve_Fizik_Kaybi/reports" / rep_name,
        ))

    # Add all 7 publication PDF & SVG figures
    for fig_i in range(1, 8):
        for ext in ("pdf", "svg"):
            fname = f"fig{fig_i}.{ext}"
            copies.append((
                REVISION_DIR / "checklist/publication" / fname,
                HERE / "05_Grafikler" / fname,
            ))

    copied_log: List[Tuple[str, str]] = []
    for src, dst in copies:
        assert src.exists(), f"Source file missing: {src}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied_log.append((str(src.relative_to(REPO_ROOT)), str(dst.relative_to(HERE))))
    return copied_log


def write_manifest_and_zip(docx_info: dict) -> dict:
    """Generate manifest.json and build the clean ZIP archive in Downloads."""
    # Exclude script, gitignore, pycache, and manifest itself from manifest entries
    excluded_names = {"manifest.json", "build_delivery.py", ".gitignore"}
    packaged_files: List[Path] = []
    for p in sorted(HERE.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts:
            continue
        if p.name in excluded_names:
            continue
        packaged_files.append(p)

    entries = []
    for p in packaged_files:
        rel = p.relative_to(HERE).as_posix()
        entries.append({
            "path": rel,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        })

    manifest = {
        "package_name": ZIP_ROOT_PREFIX,
        "date": "2026-12-24",
        "checklist_summary": {
            "total": 39,
            "completed": 34,
            "partial_external_evidence": 5,
            "partial_items": ["1.2", "4.1", "4.2", "6.1", "8.1"],
            **docx_info,
        },
        "file_count": len(entries),
        "total_uncompressed_bytes": sum(e["bytes"] for e in entries),
        "files": entries,
    }
    manifest_path = HERE / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build ZIP containing all packaged_files + manifest.json under clean root prefix
    with zipfile.ZipFile(FINAL_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in packaged_files + [manifest_path]:
            arcname = f"{ZIP_ROOT_PREFIX}/{p.relative_to(HERE).as_posix()}"
            zf.write(p, arcname=arcname)

    # Verify ZIP integrity
    with zipfile.ZipFile(FINAL_ZIP_PATH, "r") as zchk:
        assert zchk.testzip() is None
        names = zchk.namelist()
        assert not any("__pycache__" in n for n in names)
        assert len(names) == len(packaged_files) + 1

    return {
        "zip_path": str(FINAL_ZIP_PATH),
        "zip_bytes": FINAL_ZIP_PATH.stat().st_size,
        "zip_sha256": sha256_file(FINAL_ZIP_PATH),
        "zip_file_count": len(packaged_files) + 1,
        "manifest_entries": len(entries),
    }


def main() -> None:
    docx_info = build_checked_docx()
    copied = copy_curated_files()
    zip_info = write_manifest_and_zip(docx_info)
    print(json.dumps({
        "docx": docx_info,
        "copied_count": len(copied),
        "zip": zip_info,
    }, indent=2))


if __name__ == "__main__":
    main()
