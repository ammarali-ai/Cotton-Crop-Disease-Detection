"""Small helper around python-docx for numbered, captioned, professional reports."""
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Calibri"


def _field(run, instr):
    a = OxmlElement("w:fldChar"); a.set(qn("w:fldCharType"), "begin")
    b = OxmlElement("w:instrText"); b.set(qn("xml:space"), "preserve"); b.text = instr
    c = OxmlElement("w:fldChar"); c.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = "(updated when the document is opened)"
    d = OxmlElement("w:fldChar"); d.set(qn("w:fldCharType"), "end")
    for el in (a, b, c, t, d):
        run._r.append(el)


class Report:
    def __init__(self):
        self.d = Document()
        st = self.d.styles
        st["Normal"].font.name = FONT
        st["Normal"].font.size = Pt(11)
        st["Normal"].element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        st["Normal"].paragraph_format.space_after = Pt(6)
        st["Normal"].paragraph_format.line_spacing = 1.15
        for i, sz in [(1, 16), (2, 13), (3, 11.5)]:
            h = st[f"Heading {i}"]
            h.font.name = FONT; h.font.size = Pt(sz); h.font.bold = True
            h.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
            h.element.rPr.rFonts.set(qn("w:asciiTheme"), FONT) if False else None
            rf = h.element.rPr.find(qn("w:rFonts"))
            if rf is None:
                rf = OxmlElement("w:rFonts"); h.element.rPr.append(rf)
            for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                rf.set(qn(k), FONT)
            for k in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                if rf.get(qn(k)) is not None:
                    del rf.attrib[qn(k)]
        st["Caption"].font.name = FONT; st["Caption"].font.size = Pt(9.5); st["Caption"].font.italic = True
        st["Caption"].font.color.rgb = RGBColor(0x33, 0x33, 0x33)
        sec = self.d.sections[0]
        sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
        sec.left_margin = sec.right_margin = Cm(2.5)
        sec.top_margin = sec.bottom_margin = Cm(2.3)
        self.fig_n = 0
        self.tab_n = 0
        self.h = [0, 0, 0]
        self.chapter_prefix = ""

    # --- structure -------------------------------------------------------
    def page_numbers(self):
        for sec in self.d.sections:
            p = sec.footer.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(); r.font.size = Pt(9)
            _field(r, "PAGE")

    def page_break(self):
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def heading(self, text, level=1, numbered=True):
        if numbered:
            self.h[level - 1] += 1
            for k in range(level, 3):
                self.h[k] = 0
            num = ".".join(str(x) for x in self.h[:level])
            text = f"{self.chapter_prefix}{num} {text}"
        return self.d.add_heading(text, level=level)

    def unnumbered(self, text, level=1):
        return self.d.add_heading(text, level=level)

    def para(self, text, bold_lead=None, align=None, size=None, italic=False):
        p = self.d.add_paragraph()
        if bold_lead:
            r = p.add_run(bold_lead); r.bold = True
        self._rich(p, text, size=size, italic=italic)
        if align == "center":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align != "left":
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        return p

    def _rich(self, p, text, size=None, italic=False):
        # **bold** segments
        parts = text.split("**")
        for i, seg in enumerate(parts):
            if not seg:
                continue
            r = p.add_run(seg); r.bold = (i % 2 == 1); r.italic = italic
            if size:
                r.font.size = Pt(size)

    def bullets(self, items, numbered=False):
        for it in items:
            p = self.d.add_paragraph(style="List Number" if numbered else "List Bullet")
            self._rich(p, it)

    def code(self, text):
        for line in text.strip("\n").split("\n"):
            p = self.d.add_paragraph()
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.left_indent = Cm(0.6)
            r = p.add_run(line); r.font.name = "Consolas"; r.font.size = Pt(9)
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)

    # --- captions / figures / tables ---------------------------------------
    def _caption(self, kind, text):
        p = self.d.add_paragraph(style="Caption")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(f"{kind} ")
        n = self.fig_n if kind == "Figure" else self.tab_n
        r2 = p.add_run()
        a = OxmlElement("w:fldSimple"); a.set(qn("w:instr"), f" SEQ {kind} \\* ARABIC ")
        rr = OxmlElement("w:r"); t = OxmlElement("w:t"); t.text = str(n); rr.append(t); a.append(rr)
        r2._r.addnext(a)
        p.add_run(f". {text}")

    def figure(self, path, caption, width_cm=15):
        self.fig_n += 1
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(path, width=Cm(width_cm))
        p.paragraph_format.keep_with_next = True
        self._caption("Figure", caption)
        return self.fig_n

    def next_fig(self):
        return self.fig_n + 1

    def next_tab(self):
        return self.tab_n + 1

    def table(self, rows, caption, widths=None, font=9.5, header=True):
        self.tab_n += 1
        self._caption("Table", caption)
        self.d.paragraphs[-1].paragraph_format.keep_with_next = True
        t = self.d.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        if widths:
            t.autofit = False
            for j, w in enumerate(widths):
                t.columns[j].width = Cm(w)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                c = t.cell(i, j); c.text = ""
                p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
                r = p.add_run(str(val)); r.font.size = Pt(font)
                if header and i == 0:
                    r.bold = True
                    sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "DCE6F1")
                    c._tc.get_or_add_tcPr().append(sh)
                if widths:
                    c.width = Cm(widths[j])
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)
        return self.tab_n

    def front_title(self, title):
        p = self.d.add_paragraph(); r = p.add_run(title); r.bold = True; r.font.size = Pt(16)
        r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)

    def toc(self, title="Table of Contents"):
        self.front_title(title)
        _field(self.d.add_paragraph().add_run(), 'TOC \\o "1-3" \\h \\z \\u')

    def list_of(self, kind, title):
        self.front_title(title)
        _field(self.d.add_paragraph().add_run(), f'TOC \\h \\z \\c "{kind}"')

    def save(self, path):
        self.page_numbers()
        self.d.save(path)
