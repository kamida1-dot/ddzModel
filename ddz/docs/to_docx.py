"""把 math_reference.md 转成 .docx（WPS 可打开）。

核心修复：LaTeX 数学命令 → Unicode 数学符号，python-docx 不认识 LaTeX。
"""
import re
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

SRC = r"c:\Users\killer\Desktop\ai\游戏脚本\ddz\docs\math_reference.md"
DST = r"c:\Users\killer\Desktop\ai\游戏脚本\ddz\docs\math_reference.docx"

# ===== LaTeX → Unicode 数学符号映射 =====
LATEX_SYMBOLS = [
    # 黑板粗体（数集）
    (r'\mathbb{R}', 'ℝ'),
    (r'\mathbb{N}', 'ℕ'),
    (r'\mathbb{Z}', 'ℤ'),
    (r'\mathbb{Q}', 'ℚ'),
    (r'\mathbb{C}', 'ℂ'),
    # 粗体字母（向量/矩阵）—— 用 Unicode 粗体数学字母
    (r'\boldsymbol{x}', '𝐱'),
    (r'\boldsymbol{y}', '𝐲'),
    (r'\boldsymbol{z}', '𝐳'),
    (r'\boldsymbol{h}', '𝐡'),
    (r'\boldsymbol{m}', '𝐦'),
    (r'\boldsymbol{g}', '𝐠'),
    (r'\boldsymbol{k}', '𝐤'),
    (r'\boldsymbol{e}', '𝐞'),
    (r'\boldsymbol{0}', '𝟎'),
    (r'\boldsymbol{\theta}', '𝛉'),
    (r'\boldsymbol{g}', '𝐠'),
    # 粗体单字符 \mathbf
    (r'\mathbf{x}', '𝐱'),
    (r'\mathbf{h}', '𝐡'),
    (r'\mathbf{W}', '𝐖'),
    (r'\mathbf{b}', '𝐛'),
    (r'\mathbf{m}', '𝐦'),
    # 花体（集合/映射）
    (r'\mathcal{S}', '𝒮'),
    (r'\mathcal{A}', '𝒜'),
    (r'\mathcal{H}', '𝒽'),
    (r'\mathcal{F}', 'ℱ'),
    (r'\mathcal{P}', '𝒫'),
    (r'\mathcal{T}', '𝒯'),
    (r'\mathcal{Q}', '𝒬'),
    (r'\mathcal{G}', '𝒢'),
    (r'\mathcal{M}', 'ℳ'),
    (r'\mathcal{D}', '𝒟'),
    # 运算符
    (r'\odot', '⊙'),
    (r'\circ', '∘'),
    (r'\oplus', '⊕'),
    (r'\otimes', '⊗'),
    (r'\otimes', '⊗'),
    (r'\prod', '∏'),
    (r'\sum', '∑'),
    (r'\max', 'max'),
    (r'\min', 'min'),
    (r'\arg\max', 'argmax'),
    # 希腊字母
    (r'\alpha', 'α'),
    (r'\beta', 'β'),
    (r'\gamma', 'γ'),
    (r'\delta', 'δ'),
    (r'\epsilon', 'ε'),
    (r'\varepsilon', 'ε'),
    (r'\eta', 'η'),
    (r'\theta', 'θ'),
    (r'\iota', 'ι'),
    (r'\kappa', 'κ'),
    (r'\lambda', 'λ'),
    (r'\mu', 'μ'),
    (r'\nu', 'ν'),
    (r'\xi', 'ξ'),
    (r'\pi', 'π'),
    (r'\rho', 'ρ'),
    (r'\sigma', 'σ'),
    (r'\tau', 'τ'),
    (r'\upsilon', 'υ'),
    (r'\phi', 'φ'),
    (r'\varphi', 'φ'),
    (r'\chi', 'χ'),
    (r'\psi', 'ψ'),
    (r'\omega', 'ω'),
    (r'\Gamma', 'Γ'),
    (r'\Delta', 'Δ'),
    (r'\Theta', 'Θ'),
    (r'\Lambda', 'Λ'),
    (r'\Xi', 'Ξ'),
    (r'\Pi', 'Π'),
    (r'\Sigma', 'Σ'),
    (r'\Omega', 'Ω'),
    # 函数名
    (r'\text{ReLU}', 'ReLU'),
    (r'\text{ReLU}', 'ReLU'),
    (r'\text{softmax}', 'softmax'),
    (r'\text{tanh}', 'tanh'),
    (r'\text{ReLU}', 'ReLU'),
    (r'\text{identity}', 'identity'),
    # 黑体 1（指示函数）
    (r'\mathbb{1}', '𝟙'),
    # 范数 |·|
    (r'\|\cdot\|', '‖·‖'),
    # 分数 \frac{a}{b} → a/b
    # 这个用正则处理
    # 上下标 ^{...} 和 _{...} → 用 Unicode 上标下标
]

# 上下标映射
SUP = {'0':'⁰','1':'¹','2':'²','3':'³','4':'⁴','5':'⁵','6':'⁶','7':'⁷','8':'⁸','9':'⁹','+':'⁺','-':'⁻','=':'⁼','(':'⁽',')':'⁾','n':'ⁿ','i':'ⁱ'}
SUB = {'0':'₀','1':'₁','2':'₂','3':'₃','4':'₄','5':'₅','6':'₆','7':'₇','8':'₈','9':'₉','+':'₊','-':'₋','=':'₌','(':'₍',')':'₎','i':'ᵢ','j':'ⱼ','k':'ₖ','l':'ₗ','m':'ₘ','n':'ₙ','p':'ₚ','r':'ᵣ','s':'ₛ','t':'ₜ','u':'ᵤ','v':'ᵥ','w':'w','x':'ₓ','y':'ᵧ','z':'_z','d':'ₐ','h':'ₕ'}

def to_sup(s):
    return ''.join(SUP.get(c, c) for c in s)

def to_sub(s):
    return ''.join(SUB.get(c, c) for c in s)

def frac_replacer(m):
    """\\frac{a}{b} → a/b"""
    return m.group(1) + '/' + m.group(2)

def subscript_replacer(m):
    """_{...} → 下标"""
    inner = m.group(1)
    if len(inner) == 1:
        return to_sub(inner)
    return '[' + inner + ']'

def superscript_replacer(m):
    """^{...} → 上标"""
    inner = m.group(1)
    if len(inner) == 1:
        return to_sup(inner)
    return '^' + inner

def latex_to_unicode(text):
    """把 LaTeX 数学片段翻译成 Unicode 符号。"""
    # \\frac{a}{b}
    text = re.sub(r'\\frac\{([^}]+)\}\{([^}]+)\}', frac_replacer, text)
    # _{...} 下标
    text = re.sub(r'_\{([^}]+)\}', subscript_replacer, text)
    # ^{...} 上标
    text = re.sub(r'\^\{([^}]+)\}', superscript_replacer, text)
    # 简单上下标 _x ^y（单字符）
    text = re.sub(r'_([a-zA-Z0-9])', lambda m: to_sub(m.group(1)), text)
    text = re.sub(r'\^([a-zA-Z0-9])', lambda m: to_sup(m.group(1)), text)
    # 符号替换（按长度从长到短，避免短匹配先吃掉长命令的一部分）
    for pat, rep in sorted(LATEX_SYMBOLS, key=lambda x: -len(x[0])):
        text = text.replace(pat, rep)
    # 清理残留的 \text{...}
    text = re.sub(r'\\text\{([^}]+)\}', r'\1', text)
    # 清理残留的 \left \right
    text = re.sub(r'\\left', '', text)
    text = re.sub(r'\\right', '', text)
    # 残留的 \boldsymbol{X}
    text = re.sub(r'\\boldsymbol\{([^}]+)\}', r'\1', text)
    # 残留的 \mathbf{X}
    text = re.sub(r'\\mathbf\{([^}]+)\}', r'\1', text)
    # 残留的 \mathbb{X}
    text = re.sub(r'\\mathbb\{([^}]+)\}', r'\1', text)
    # 残留的 \mathcal{X}
    text = re.sub(r'\\mathcal\{([^}]+)\}', r'\1', text)
    return text

# ===== 文档构建 =====
doc = Document()

style = doc.styles['Normal']
style.font.name = 'Arial'
style.font.size = Pt(11)
style.element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
style.paragraph_format.line_spacing = 1.25

for h_level, size in [('Title', 22), ('Heading 1', 16), ('Heading 2', 13), ('Heading 3', 11)]:
    hs = doc.styles[h_level]
    hs.font.name = 'Arial'
    hs.element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
    hs.font.bold = True
    hs.font.size = Pt(size)

def add_mixed(paragraph, text):
    """把含 $...$ 数学公式和 **...** 粗体、`...` 行内代码的文本写入段落。"""
    parts = re.split(r'(\$[^$]+\$)', text)
    for p in parts:
        if not p:
            continue
        if p.startswith('$') and p.endswith('$'):
            # 数学公式：剥 $ 后 LaTeX→Unicode，用 Cambria Math
            math_text = latex_to_unicode(p[1:-1])
            run = paragraph.add_run(math_text)
            run.font.italic = False  # Unicode 数学符号自带样式
            run.font.name = 'Cambria Math'
            run.element.rPr.rFonts.set(qn('w:eastAsia'), 'Cambria Math')
            run.font.size = Pt(11)
        else:
            sub = re.split(r'(\*\*[^*]+\*\*|`[^`]+`)', p)
            for s in sub:
                if not s:
                    continue
                if s.startswith('**') and s.endswith('**'):
                    run = paragraph.add_run(latex_to_unicode(s[2:-2]))
                    run.font.bold = True
                elif s.startswith('`') and s.endswith('`'):
                    run = paragraph.add_run(s[1:-1])
                    run.font.name = 'Consolas'
                    run.font.color.rgb = RGBColor(0xC7, 0x25, 0x4E)
                else:
                    paragraph.add_run(latex_to_unicode(s))

with open(SRC, encoding='utf-8') as f:
    lines = f.readlines()

i = 0
while i < len(lines):
    line = lines[i].rstrip('\n')

    if not line.strip():
        i += 1
        continue

    if line.startswith('# ') and not line.startswith('## '):
        p = doc.add_paragraph(style='Title')
        add_mixed(p, line[2:].strip())
        i += 1
        continue
    if line.startswith('## '):
        p = doc.add_paragraph(style='Heading 1')
        add_mixed(p, line[3:].strip())
        i += 1
        continue
    if line.startswith('### '):
        p = doc.add_paragraph(style='Heading 2')
        add_mixed(p, line[4:].strip())
        i += 1
        continue
    if line.startswith('#### '):
        p = doc.add_paragraph(style='Heading 3')
        add_mixed(p, line[5:].strip())
        i += 1
        continue

    if line.startswith('```'):
        i += 1
        code_lines = []
        while i < len(lines) and not lines[i].startswith('```'):
            code_lines.append(lines[i].rstrip('\n'))
            i += 1
        i += 1
        p = doc.add_paragraph()
        for cl in code_lines:
            run = p.add_run(cl + '\n')
            run.font.name = 'Consolas'
            run.font.size = Pt(9)
        continue

    if line.strip().startswith('|') and i + 1 < len(lines) and re.match(r'^\|[\s\-:|]+\|$', lines[i+1].strip()):
        header_cells = [c.strip() for c in line.strip().strip('|').split('|')]
        i += 2
        rows = []
        while i < len(lines) and lines[i].strip().startswith('|'):
            cells = [c.strip() for c in lines[i].strip().strip('|').split('|')]
            rows.append(cells)
            i += 1
        table = doc.add_table(rows=1 + len(rows), cols=len(header_cells))
        table.style = 'Light Grid Accent 1'
        for j, h in enumerate(header_cells):
            cell = table.rows[0].cells[j]
            cell.text = ''
            p = cell.paragraphs[0]
            run = p.add_run(latex_to_unicode(h))
            run.font.bold = True
            run.font.size = Pt(10)
            run.font.name = 'Arial'
            run.element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                if ci >= len(header_cells):
                    break
                cell = table.rows[ri + 1].cells[ci]
                cell.text = ''
                p = cell.paragraphs[0]
                run = p.add_run(latex_to_unicode(val))
                run.font.size = Pt(10)
                run.font.name = 'Arial'
                run.element.rPr.rFonts.set(qn('w:eastAsia'), 'Microsoft YaHei')
        continue

    if line.startswith('>'):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(1)
        add_mixed(p, line.lstrip('>').strip())
        i += 1
        continue

    m = re.match(r'^[-*] (.+)', line)
    if m:
        p = doc.add_paragraph(style='List Bullet')
        add_mixed(p, m.group(1))
        i += 1
        continue

    m = re.match(r'^(\d+)\. (.+)', line)
    if m:
        p = doc.add_paragraph(style='List Number')
        add_mixed(p, m.group(2))
        i += 1
        continue

    if line.strip().startswith('$$'):
        formula_lines = []
        i += 1
        while i < len(lines) and not lines[i].strip().startswith('$$'):
            formula_lines.append(lines[i].rstrip('\n'))
            i += 1
        i += 1
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for fl in formula_lines:
            run = p.add_run(latex_to_unicode(fl) + '\n')
            run.font.italic = False
            run.font.name = 'Cambria Math'
            run.font.size = Pt(11)
        continue

    p = doc.add_paragraph()
    add_mixed(p, line)
    i += 1

doc.save(DST)
print(f"已保存 -> {DST}")
