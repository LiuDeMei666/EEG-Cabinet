from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = PROJECT_ROOT / "docs" / "EEG-Cabinet_论文中文初稿_v0.2.md"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "doc" / "EEG-Cabinet_论文中文初稿_v0.2.docx"


def _font(run, western: str, east_asia: str, size: float, bold: bool | None = None):
    run.font.name = western
    run._element.rPr.rFonts.set(qn("w:eastAsia"), east_asia)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold


def _set_cell_shading(cell, fill: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), fill)
    properties.append(shading)


def _page_number(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    field_begin = OxmlElement("w:fldChar")
    field_begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = "PAGE"
    field_end = OxmlElement("w:fldChar")
    field_end.set(qn("w:fldCharType"), "end")
    run._r.extend([field_begin, instruction, field_end])
    _font(run, "Times New Roman", "宋体", 9)


def _clean_math_text(text: str) -> str:
    cleaned = text.replace(r"\(", "").replace(r"\)", "")
    cleaned = re.sub(r"\\operatorname\{([^{}]+)\}", r"\1", cleaned)
    cleaned = re.sub(r"\\mathrm\{([^{}]+)\}", r"\1", cleaned)
    cleaned = re.sub(r"\\text\{([^{}]+)\}", r"\1", cleaned)
    cleaned = re.sub(r"\\frac\{([^{}]+)\}\s*\{([^{}]+)\}", r"(\1)/(\2)", cleaned)
    cleaned = re.sub(r"\\mathcal\s*\{?([A-Za-z])\}?", r"\1", cleaned)
    replacements = {
        r"\not\models": "⊭",
        r"\models": "⊨",
        r"\rightarrow": "→",
        r"\arg\min": "arg min",
        r"\ldots": "…",
        r"\theta": "θ",
        r"\pi": "π",
        r"\in": "∈",
        r"\ge": "≥",
        r"\le": "≤",
    }
    for source, target in replacements.items():
        cleaned = cleaned.replace(source, target)
    cleaned = re.sub(r"_\{([^{}]+)\}", r"_\1", cleaned)
    cleaned = cleaned.replace(r"\{", "{").replace(r"\}", "}")
    cleaned = cleaned.replace("{", "").replace("}", "")
    cleaned = cleaned.replace("\\", "")
    return cleaned


def _add_inline(paragraph, text: str) -> None:
    text = _clean_math_text(text)
    fragments = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for fragment in fragments:
        if not fragment:
            continue
        if fragment.startswith("**") and fragment.endswith("**"):
            run = paragraph.add_run(fragment[2:-2])
            _font(run, "Times New Roman", "宋体", 10.5, bold=True)
        elif fragment.startswith("`") and fragment.endswith("`"):
            run = paragraph.add_run(fragment[1:-1])
            _font(run, "Consolas", "等线", 9.5)
            run.font.color.rgb = RGBColor(80, 45, 20)
        else:
            run = paragraph.add_run(fragment)
            _font(run, "Times New Roman", "宋体", 10.5)


def _parse_table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in lines
    ]
    header = rows[0]
    body = [
        row
        for row in rows[1:]
        if not all(re.fullmatch(r":?-{3,}:?", cell.replace(" ", "")) for cell in row)
    ]
    return header, body


def build(source: Path, output: Path) -> Path:
    document = Document()
    section = document.sections[0]
    section.page_height = Cm(29.7)
    section.page_width = Cm(21.0)
    section.top_margin = Cm(2.4)
    section.bottom_margin = Cm(2.2)
    section.left_margin = Cm(2.6)
    section.right_margin = Cm(2.4)
    section.header_distance = Cm(1.2)
    section.footer_distance = Cm(1.1)

    styles = document.styles
    normal = styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    normal.paragraph_format.first_line_indent = Cm(0.74)
    normal.paragraph_format.space_after = Pt(2)

    for style_name, size, color in [
        ("Title", 20, "17365D"),
        ("Heading 1", 15, "17365D"),
        ("Heading 2", 12.5, "1F4E79"),
        ("Heading 3", 11, "2F5597"),
    ]:
        style = styles[style_name]
        style.font.name = "Arial"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style.paragraph_format.keep_with_next = True
        style.paragraph_format.space_before = Pt(12 if style_name != "Title" else 0)
        style.paragraph_format.space_after = Pt(6)

    if "Code Block" not in styles:
        code_style = styles.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
        code_style.font.name = "Consolas"
        code_style._element.rPr.rFonts.set(qn("w:eastAsia"), "等线")
        code_style.font.size = Pt(8.5)
        code_style.paragraph_format.left_indent = Cm(0.7)
        code_style.paragraph_format.right_indent = Cm(0.5)
        code_style.paragraph_format.first_line_indent = Cm(0)
        code_style.paragraph_format.space_before = Pt(4)
        code_style.paragraph_format.space_after = Pt(4)

    header = section.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = header.add_run("EEG-Cabinet 中文论文初稿 v0.2")
    _font(run, "Arial", "微软雅黑", 8.5)
    run.font.color.rgb = RGBColor(95, 95, 95)
    _page_number(section.footer.paragraphs[0])

    lines = source.read_text(encoding="utf-8").splitlines()
    first_title = next(line[2:].strip() for line in lines if line.startswith("# "))
    title = document.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_before = Pt(30)
    title.paragraph_format.space_after = Pt(14)
    title_run = title.add_run(first_title)
    _font(title_run, "Arial", "微软雅黑", 20, bold=True)
    meta = document.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.paragraph_format.first_line_indent = Cm(0)
    meta_run = meta.add_run("方法与实验协议初稿 · 2026-07-27")
    _font(meta_run, "Arial", "微软雅黑", 10)
    meta_run.font.color.rgb = RGBColor(90, 90, 90)

    in_code = False
    code_lines: list[str] = []
    in_equation = False
    equation_lines: list[str] = []
    index = 0
    title_consumed = False
    while index < len(lines):
        line = lines[index]
        if line.startswith("# ") and not title_consumed:
            title_consumed = True
            index += 1
            continue
        if line.strip().startswith("```"):
            if in_code:
                paragraph = document.add_paragraph(style="Code Block")
                paragraph.paragraph_format.first_line_indent = Cm(0)
                code_run = paragraph.add_run("\n".join(code_lines))
                _font(code_run, "Consolas", "等线", 8.5)
                shading = OxmlElement("w:shd")
                shading.set(qn("w:fill"), "F3F6F9")
                paragraph._p.get_or_add_pPr().append(shading)
                code_lines = []
                in_code = False
            else:
                in_code = True
            index += 1
            continue
        if in_code:
            code_lines.append(line)
            index += 1
            continue
        if line.strip() == r"\[":
            in_equation = True
            equation_lines = []
            index += 1
            continue
        if line.strip() == r"\]" and in_equation:
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.first_line_indent = Cm(0)
            equation = _clean_math_text(" ".join(item.strip() for item in equation_lines))
            run = paragraph.add_run(equation)
            _font(run, "Cambria Math", "宋体", 10.5)
            in_equation = False
            index += 1
            continue
        if in_equation:
            equation_lines.append(line)
            index += 1
            continue
        if line.startswith("|") and "|" in line[1:]:
            table_lines = []
            while index < len(lines) and lines[index].startswith("|"):
                table_lines.append(lines[index])
                index += 1
            header_cells, body_rows = _parse_table(table_lines)
            table = document.add_table(rows=1, cols=len(header_cells))
            table.style = "Table Grid"
            table.autofit = True
            for column, text in enumerate(header_cells):
                cell = table.rows[0].cells[column]
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                _set_cell_shading(cell, "D9EAF7")
                paragraph = cell.paragraphs[0]
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                paragraph.paragraph_format.first_line_indent = Cm(0)
                run = paragraph.add_run(text)
                _font(run, "Arial", "微软雅黑", 9, bold=True)
            for row_index, row in enumerate(body_rows):
                cells = table.add_row().cells
                for column, text in enumerate(row):
                    paragraph = cells[column].paragraphs[0]
                    paragraph.paragraph_format.first_line_indent = Cm(0)
                    _add_inline(paragraph, text)
                    for run in paragraph.runs:
                        run.font.size = Pt(9)
                    if row_index % 2:
                        _set_cell_shading(cells[column], "F7FAFC")
            document.add_paragraph().paragraph_format.space_after = Pt(0)
            continue
        if not line.strip():
            index += 1
            continue
        heading_match = re.match(r"^(#{2,4})\s+(.+)$", line)
        if heading_match:
            markdown_level = len(heading_match.group(1))
            word_level = max(1, markdown_level - 1)
            document.add_heading(heading_match.group(2).strip(), level=word_level)
            index += 1
            continue
        if re.match(r"^\d+\.\s+", line):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.74)
            paragraph.paragraph_format.first_line_indent = Cm(-0.74)
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.paragraph_format.keep_together = True
            _add_inline(paragraph, line)
            index += 1
            continue
        if line.startswith("- "):
            paragraph = document.add_paragraph(style="List Bullet")
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.paragraph_format.line_spacing = 1.15
            paragraph.paragraph_format.keep_together = True
            _add_inline(paragraph, line[2:])
            index += 1
            continue
        paragraph = document.add_paragraph()
        _add_inline(paragraph, line.strip())
        index += 1

    output.parent.mkdir(parents=True, exist_ok=True)
    document.save(output)
    return output


if __name__ == "__main__":
    source_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_SOURCE
    output_path = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else DEFAULT_OUTPUT
    print(build(source_path, output_path))
