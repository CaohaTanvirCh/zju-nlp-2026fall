"""Step 6: Build Word (.docx), PDF (.pdf), and plain-text deduplication (.txt) reports."""

from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from config import REPORT_DIR


def set_run_font(run, ascii_font="Times New Roman", east_asia="宋体", size=None, bold=None):
    run.font.name = ascii_font
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), ascii_font)
    rfonts.set(qn("w:hAnsi"), ascii_font)
    rfonts.set(qn("w:eastAsia"), east_asia)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if bold:
        run.font.color.rgb = RGBColor(0, 0, 0)


def add_table_borders(table, size=4, color="808080"):
    tbl = table._tbl
    tblPr = tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), str(size))
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), color)
        borders.append(el)
    tblPr.append(borders)


def style_docx(src: Path, dst: Path) -> None:
    doc = Document(str(src))
    for p in doc.paragraphs:
        sname = p.style.name
        if sname == "Heading 1":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(10)
            for r in p.runs:
                set_run_font(r, "Times New Roman", "黑体", 18, True)
        elif sname.startswith("Heading"):
            p.paragraph_format.space_before = Pt(10)
            p.paragraph_format.space_after = Pt(6)
            for r in p.runs:
                set_run_font(r, "Times New Roman", "黑体", 14 if sname == "Heading 2" else 12, True)
        else:
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.45
            p.paragraph_format.space_after = Pt(3)
            for r in p.runs:
                set_run_font(r, "Times New Roman", "宋体", 10.5)

    for p in doc.paragraphs:
        if p._element.findall(".//" + qn("w:drawing")):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)

    for table in doc.tables:
        try:
            table.style = "Table Grid"
        except KeyError:
            add_table_borders(table)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        num_cols = len(table.columns)
        for i, row in enumerate(table.rows):
            for c_idx, cell in enumerate(row.cells):
                if num_cols >= 8:
                    cell.width = Cm(3.9 if c_idx == 0 else 1.32)
                for p in cell.paragraphs:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if (num_cols >= 8 and c_idx == 0 and i > 0) else WD_ALIGN_PARAGRAPH.CENTER
                    p.paragraph_format.first_line_indent = Cm(0)
                    p.paragraph_format.line_spacing = 1.15
                    for r in p.runs:
                        set_run_font(r, "Times New Roman", "宋体", 8.5 if num_cols >= 8 else 9.0, True if i == 0 else None)

    doc.save(str(dst))


def export_plain_text(md_text: str, txt_path: Path) -> None:
    """Strip markdown image links and formatting into clean plain-text for anti-plagiarism submission."""
    lines = []
    for line in md_text.splitlines():
        if re.match(r"^\s*!\[.*\]\(.*\)\s*$", line):
            continue
        cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", line)
        cleaned = cleaned.replace("**", "").replace("`", "")
        lines.append(cleaned)
    txt_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    md_path = REPORT_DIR / "大作业报告_选题三.md"
    raw_docx = REPORT_DIR / "_raw_report.docx"
    final_docx = REPORT_DIR / "大作业报告_选题三.docx"
    final_pdf = REPORT_DIR / "大作业报告_选题三.pdf"
    plain_txt = REPORT_DIR / "大作业报告_选题三_纯文字查重版.txt"

    if not md_path.exists():
        raise FileNotFoundError(f"Missing markdown report: {md_path}")

    # 1. Pandoc -> raw docx (resolve relative image paths from REPORT_DIR)
    subprocess.run(
        [
            "pandoc",
            str(md_path),
            "-o",
            str(raw_docx),
            "--resource-path",
            f"{REPORT_DIR}:{REPORT_DIR.parent / 'results' / 'figures'}:{REPORT_DIR.parent / 'results' / 'screenshots'}",
        ],
        cwd=str(REPORT_DIR),
        check=True,
    )

    # 2. Apply Chinese academic report formatting
    style_docx(raw_docx, final_docx)
    raw_docx.unlink(missing_ok=True)
    print(f"Built DOCX: {final_docx}")

    # 3. LibreOffice headless -> PDF
    subprocess.run(
        [
            "soffice",
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(REPORT_DIR),
            str(final_docx),
        ],
        check=True,
    )
    print(f"Built PDF: {final_pdf}")

    # 4. Plain-text version
    export_plain_text(md_path.read_text(encoding="utf-8"), plain_txt)
    print(f"Built plain text: {plain_txt}")


if __name__ == "__main__":
    main()
