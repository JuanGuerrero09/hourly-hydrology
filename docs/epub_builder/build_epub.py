"""Compile Markdown chapters + high-contrast PNG diagrams/equations into a Kindle-ready EPUB 3 (+ NCX)."""

from __future__ import annotations

import html
import re
import uuid
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path("/home/juanguerrero09/hourly-hydrology/docs/epub_builder")
CHAP_DIR = BASE_DIR / "chapters"
DIAG_DIR = BASE_DIR / "assets" / "diagrams"
EQ_DIR = BASE_DIR / "assets" / "equations"
OUT_EPUB = Path("/home/juanguerrero09/hourly-hydrology/docs/guia_completa_hidrologia_downscaling.epub")

BOOK_TITLE = "De las Fundaciones del Deep Learning a la Hidrología Horaria y el Downscaling de Precipitación"
BOOK_SUBTITLE = "Guía Teórica y Práctica Completa: LSTM, U-Net, Kratzert (2018) a CAMELS-DE-1h (2026), Downscaling Probabilístico y Arquitecturas Acopladas"
BOOK_AUTHOR = "Compilación Técnica — Juan David Guerrero Delgado (IHE Delft / ECMWF)"
BOOK_LANG = "es"
BOOK_ID = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_DNS, 'hourly-hydrology.precipscaler.kindle.v1')}"

BOOK_STRUCTURE = [
    ("part", "parte1", "Parte I: Fundamentos del Deep Learning para Ciencias de la Tierra",
     "Tensores, optimización, convoluciones, arquitectura U-Net, memoria secuencial en LSTM, condicionamiento FiLM, grafos fluviales (GNN) y modelos generativos."),
    ("chap", "ch01", "Capítulo 1: Tensores, Optimización y Backpropagation desde Cero"),
    ("chap", "ch02", "Capítulo 2: Redes Convolucionales (CNN) y la Arquitectura U-Net"),
    ("chap", "ch03", "Capítulo 3: Redes Recurrentes (RNN), LSTM y Memoria a Largo Plazo"),
    ("chap", "ch04", "Capítulo 4: Condicionamiento, Atención, Grafos (GNN) y Modelos Generativos"),

    ("part", "parte2", "Parte II: Hidrología Regional con Deep Learning (2018 a 2026)",
     "De Kratzert (2018) y la EA-LSTM a las arquitecturas multi-escala MF-LSTM y MTS-LSTM, CAMELS-DE-1h, AIFL, operación en tiempo real y los resultados reales de hourly-hydrology."),
    ("chap", "ch05", "Capítulo 5: La Revolución del Modelado Regional (Kratzert 2018–2019 y EA-LSTM)"),
    ("chap", "ch06", "Capítulo 6: Escala Horaria y Arquitecturas Multi-Escala (Gauch 2021 y MF/MTS-LSTM)"),
    ("chap", "ch07", "Capítulo 7: Frontera Reciente en Hidrología Deep Learning (2022–2026)"),
    ("chap", "ch08", "Capítulo 8: Laboratorio Práctico — El Repositorio hourly-hydrology y sus Resultados"),

    ("part", "parte3", "Parte III: Downscaling Espaciotemporal de Precipitación",
     "Física y geometría del downscaling, reglas de puntuación estrictamente propias (CRPS, fCRPS, afCRPS), emma_downscaler, HourGlass-3D-UNet y verificación probabilística y espectral."),
    ("chap", "ch09", "Capítulo 9: Física, Datos y Geometría del Downscaling de Precipitación"),
    ("chap", "ch10", "Capítulo 10: Reglas de Puntuación Estrictamente Propias — CRPS, fCRPS y afCRPS"),
    ("chap", "ch11", "Capítulo 11: Arquitecturas de Downscaling — De emma_downscaler a HourGlass-3D-UNet"),
    ("chap", "ch12", "Capítulo 12: Verificación Probabilística, Espacial y Espectral del Downscaling"),

    ("part", "parte4", "Parte IV: La Tesis MSc y Arquitecturas Acopladas",
     "Síntesis de la propuesta de tesis en IHE Delft / ECMWF, ecosistema de pronósticos multi-resolución y hoja de ruta comparativa de cuatro approaches acoplados."),
    ("chap", "ch13", "Capítulo 13: Síntesis de la Tesis MSc (IHE Delft / ECMWF) — Problema, Datos y Preguntas Abiertas"),
    ("chap", "ch14", "Capítulo 14: Posibles Approaches, Estrategias de Diseño y Hoja de Ruta Experimental"),

    ("part", "apendices", "Apéndices de Referencia Rápida",
     "Glosario técnico bilingüe y tablas maestras de dimensiones de tensores, hiperparámetros y datasets para consulta rápida en Kindle."),
    ("chap", "app_a", "Apéndice A: Glosario Técnico Bilingüe"),
    ("chap", "app_b", "Apéndice B: Hoja de Referencia Rápida (Dimensiones, Hiperparámetros y Datasets)"),
]

CSS = """@charset "utf-8";

body {
    font-family: Georgia, "Bookerly", serif;
    line-height: 1.55;
    color: #111111;
    margin: 0;
    padding: 0 0.4em;
    text-align: justify;
    hyphens: auto;
}

h1, h2, h3, h4 {
    font-family: "Helvetica Neue", Arial, sans-serif;
    color: #000000;
    text-align: left;
    page-break-after: avoid;
    break-after: avoid;
}

h1 {
    font-size: 1.55em;
    line-height: 1.25;
    margin-top: 0.4em;
    margin-bottom: 0.8em;
    padding-bottom: 0.35em;
    border-bottom: 2px solid #111111;
}

h2 {
    font-size: 1.22em;
    margin-top: 1.45em;
    margin-bottom: 0.55em;
    border-bottom: 1px solid #888888;
    padding-bottom: 0.18em;
}

h3 {
    font-size: 1.06em;
    margin-top: 1.15em;
    margin-bottom: 0.4em;
}

p {
    margin: 0.55em 0;
    text-indent: 0;
}

ul, ol {
    margin: 0.5em 0 0.7em 1.25em;
    padding: 0;
}

li {
    margin-bottom: 0.32em;
    text-align: left;
}

code {
    font-family: "Courier New", Courier, monospace;
    font-size: 0.88em;
    background-color: #F2F2F2;
    padding: 0.06em 0.22em;
    border-radius: 2px;
}

pre {
    font-family: "Courier New", Courier, monospace;
    font-size: 0.78em;
    line-height: 1.38;
    background-color: #F6F6F6;
    border: 1px solid #CCCCCC;
    border-left: 3px solid #222222;
    padding: 0.65em 0.75em;
    margin: 0.85em 0;
    white-space: pre-wrap;
    word-wrap: break-word;
    text-align: left;
    page-break-inside: avoid;
    break-inside: avoid;
}

pre code {
    background-color: transparent;
    padding: 0;
    font-size: 1em;
}

blockquote {
    margin: 0.9em 0;
    padding: 0.6em 0.85em;
    background-color: #F4F4F4;
    border-left: 4px solid #111111;
    font-size: 0.94em;
    text-align: left;
    page-break-inside: avoid;
    break-inside: avoid;
}

blockquote p {
    margin: 0.25em 0;
}

.figure-block {
    margin: 1.0em 0;
    text-align: center;
    page-break-inside: avoid;
    break-inside: avoid;
}

.figure-block img {
    max-width: 100%;
    height: auto;
    border: 1px solid #CCCCCC;
}

.figure-caption {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 0.82em;
    color: #333333;
    margin-top: 0.35em;
    text-align: center;
    line-height: 1.35;
}

.eq-block {
    margin: 0.85em 0;
    text-align: center;
    page-break-inside: avoid;
    break-inside: avoid;
}

.eq-block img {
    max-width: 98%;
    max-height: 5.5em;
    height: auto;
}

.eq-caption {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 0.78em;
    color: #444444;
    margin-top: 0.2em;
    text-align: center;
}

table {
    width: 100%;
    border-collapse: collapse;
    margin: 0.9em 0;
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 0.78em;
    line-height: 1.32;
    text-align: left;
}

th, td {
    border: 1px solid #555555;
    padding: 0.35em 0.42em;
    vertical-align: top;
}

th {
    background-color: #E5E5E5;
    font-weight: bold;
    color: #000000;
}

tr:nth-child(even) td {
    background-color: #FAFAFA;
}

.part-page {
    text-align: left;
    margin-top: 22%;
    padding: 1.2em 0.8em;
    border-top: 3px solid #111111;
    border-bottom: 1px solid #111111;
}

.part-label {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 0.88em;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #444444;
    margin-bottom: 0.4em;
}

.part-title {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 1.65em;
    font-weight: bold;
    line-height: 1.22;
    color: #000000;
    margin: 0.2em 0 0.6em 0;
    border: none;
}

.part-desc {
    font-size: 0.96em;
    color: #222222;
    line-height: 1.5;
}

.title-page {
    text-align: left;
    margin-top: 12%;
    padding: 0.5em;
}

.cover-wrap {
    text-align: center;
    margin: 0;
    padding: 0;
}

.cover-wrap img {
    max-width: 100%;
    max-height: 98vh;
    height: auto;
}
"""


def inline_md(text: str) -> str:
    """Convert inline markdown (code, bold, italic) to valid XHTML."""
    # Split on backtick code spans first so inner chars are preserved literally
    parts = re.split(r"(`[^`]+`)", text)
    out = []
    for i, part in enumerate(parts):
        if i % 2 == 1:
            out.append(f"<code>{html.escape(part[1:-1])}</code>")
        else:
            s = html.escape(part)
            # Bold **...**
            s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
            # Italic *...*
            s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)
            out.append(s)
    return "".join(out)


def md_to_xhtml_body(md_text: str, used_images: set[str]) -> str:
    """Convert chapter Markdown with [[EQ:...]] and [[FIG:...]] directives into strict XHTML."""
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code block
        if stripped.startswith("```"):
            code_lines = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # skip closing ```
            code_html = html.escape("\n".join(code_lines))
            out.append(f"<pre><code>{code_html}</code></pre>")
            continue

        # Equation directive [[EQ:id|caption]]
        m_eq = re.match(r"^\[\[EQ:([a-zA-Z0-9_\-]+)(?:\|(.*))?\]\]$", stripped)
        if m_eq:
            eq_id = m_eq.group(1)
            caption = (m_eq.group(2) or "").strip()
            img_rel = f"images/equations/{eq_id}.png"
            used_images.add(img_rel)
            alt = html.escape(caption or eq_id)
            cap_html = f'<div class="eq-caption">{inline_md(caption)}</div>' if caption else ""
            out.append(
                f'<div class="eq-block"><img src="{img_rel}" alt="{alt}"/>{cap_html}</div>'
            )
            i += 1
            continue

        # Figure directive [[FIG:id|caption]]
        m_fig = re.match(r"^\[\[FIG:([a-zA-Z0-9_\-]+)(?:\|(.*))?\]\]$", stripped)
        if m_fig:
            fig_id = m_fig.group(1)
            caption = (m_fig.group(2) or "").strip()
            img_rel = f"images/diagrams/{fig_id}.png"
            used_images.add(img_rel)
            alt = html.escape(caption or fig_id)
            cap_html = f'<div class="figure-caption">{inline_md(caption)}</div>' if caption else ""
            out.append(
                f'<div class="figure-block"><img src="{img_rel}" alt="{alt}"/>{cap_html}</div>'
            )
            i += 1
            continue

        # Headings
        m_h = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_h:
            lvl = len(m_h.group(1))
            out.append(f"<h{lvl}>{inline_md(m_h.group(2).strip())}</h{lvl}>")
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            bq_lines = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            bq_text = " ".join(bq_lines)
            out.append(f"<blockquote><p>{inline_md(bq_text)}</p></blockquote>")
            continue

        # Markdown Table
        if stripped.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            header_cells = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2  # skip header and separator
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                row_cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                rows.append(row_cells)
                i += 1
            thead = "<tr>" + "".join(f"<th>{inline_md(c)}</th>" for c in header_cells) + "</tr>"
            tbody_rows = []
            for r in rows:
                # Pad/trim to header length
                padded = (r + [""] * len(header_cells))[:len(header_cells)]
                tbody_rows.append("<tr>" + "".join(f"<td>{inline_md(c)}</td>" for c in padded) + "</tr>")
            out.append(f"<table><thead>{thead}</thead><tbody>{''.join(tbody_rows)}</tbody></table>")
            continue

        # Unordered list
        if re.match(r"^[-*]\s+", stripped):
            items = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                items.append(re.sub(r"^[-*]\s+", "", lines[i].strip()))
                i += 1
            li_html = "".join(f"<li>{inline_md(it)}</li>" for it in items)
            out.append(f"<ul>{li_html}</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                items.append(re.sub(r"^\d+\.\s+", "", lines[i].strip()))
                i += 1
            li_html = "".join(f"<li>{inline_md(it)}</li>" for it in items)
            out.append(f"<ol>{li_html}</ol>")
            continue

        # Regular paragraph
        para_lines = []
        while i < n:
            cur = lines[i].strip()
            if (
                not cur
                or cur.startswith("#")
                or cur.startswith("```")
                or cur.startswith(">")
                or cur.startswith("[[EQ:")
                or cur.startswith("[[FIG:")
                or (cur.startswith("|") and i + 1 < n and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()))
                or re.match(r"^[-*]\s+", cur)
                or re.match(r"^\d+\.\s+", cur)
            ):
                break
            para_lines.append(cur)
            i += 1
        out.append(f"<p>{inline_md(' '.join(para_lines))}</p>")

    return "\n".join(out)


def wrap_xhtml(title: str, body_html: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="es" lang="es">\n'
        "<head>\n"
        f"  <title>{html.escape(title)}</title>\n"
        '  <meta charset="utf-8"/>\n'
        '  <link rel="stylesheet" type="text/css" href="styles.css"/>\n'
        "</head>\n"
        "<body>\n"
        f"{body_html}\n"
        "</body>\n"
        "</html>\n"
    )


def build():
    used_images: set[str] = {"images/diagrams/cover.png"}
    xhtml_files: list[tuple[str, str, str, bool]] = []  # (id, filename, title, is_part)
    rendered_pages: dict[str, str] = {}

    # 1. Cover page
    cover_xhtml = wrap_xhtml(
        "Portada",
        '<div class="cover-wrap"><img src="images/diagrams/cover.png" alt="Portada"/></div>'
    )
    xhtml_files.append(("cover", "cover.xhtml", "Portada", False))
    rendered_pages["cover.xhtml"] = cover_xhtml

    # 2. Title & About page
    title_body = f"""
<div class="title-page">
  <h1>{html.escape(BOOK_TITLE)}</h1>
  <p><strong>{html.escape(BOOK_SUBTITLE)}</strong></p>
  <p>{html.escape(BOOK_AUTHOR)}</p>
  <hr/>
  <p><strong>Fuentes integradas en esta edición:</strong></p>
  <ul>
    <li>Repositorio <code>hourly-hydrology</code> (arquitecturas LSTM, EA-LSTM, MF-LSTM, MTS-LSTM, experimentos E1 a E7c y resultados del test ciego 2014–2018 en CAMELS-DE-1h).</li>
    <li>Literatura hidrológica de referencia (2018 a 2026): Kratzert et al. (2018, 2019a, 2019b, 2023, 2024), Gauch et al. (2021), Frame et al. (2022), Bassi et al., Acuña Espinoza et al. (2025/2026), Taccari et al. (2026, AIFL) y Dolich et al. (2026, CAMELS-DE-1h).</li>
    <li>Repositorios <code>precipscaler</code> y <code>emma_downscaler</code> (guía teórica, <code>afCRPS</code>, <code>TrajectoryUNet</code>, <code>HourGlass-3D-UNet</code>, <code>findings.md</code> y 9 referencias de downscaling probabilístico de 2023 a 2026).</li>
    <li>Propuesta de tesis MSc (IHE Delft / ECMWF): <em>Development of a Deep Learning Model for Hourly Flow Rate Prediction Using Weather Forecasts with Different Temporal Resolutions</em>.</li>
  </ul>
  <p><em>Formato optimizado para lectura en Kindle e-ink con ecuaciones y diagramas de arquitectura en alta resolución.</em></p>
</div>
"""
    xhtml_files.append(("titlepage", "titlepage.xhtml", "Portadilla y Fuentes", False))
    rendered_pages["titlepage.xhtml"] = wrap_xhtml("Portadilla", title_body)

    # 3. Parts & Chapters
    total_words = 0
    for entry in BOOK_STRUCTURE:
        kind = entry[0]
        if kind == "part":
            _, pid, ptitle, pdesc = entry
            body = (
                '<div class="part-page">'
                f'<div class="part-label">Sección</div>'
                f'<h1 class="part-title">{html.escape(ptitle)}</h1>'
                f'<p class="part-desc">{html.escape(pdesc)}</p>'
                "</div>"
            )
            fname = f"{pid}.xhtml"
            xhtml_files.append((pid, fname, ptitle, True))
            rendered_pages[fname] = wrap_xhtml(ptitle, body)
        else:
            _, cid, ctitle = entry
            md_path = CHAP_DIR / f"{cid}.md"
            if not md_path.exists():
                raise FileNotFoundError(f"Missing chapter markdown: {md_path}")
            md_text = md_path.read_text(encoding="utf-8")
            total_words += len(md_text.split())
            body = md_to_xhtml_body(md_text, used_images)
            fname = f"{cid}.xhtml"
            xhtml_files.append((cid, fname, ctitle, False))
            rendered_pages[fname] = wrap_xhtml(ctitle, body)

    # Validate every XHTML page is well-formed XML
    for fname, xhtml_str in rendered_pages.items():
        try:
            ET.fromstring(xhtml_str.encode("utf-8"))
        except ET.ParseError as exc:
            raise RuntimeError(f"XML parse error in {fname}: {exc}") from exc

    # 4. Navigation document (EPUB 3 nav.xhtml)
    nav_items = []
    for fid, fname, title, is_part in xhtml_files:
        if fid == "cover":
            continue
        cls = ' class="toc-part"' if is_part else ""
        nav_items.append(f'      <li{cls}><a href="{fname}">{html.escape(title)}</a></li>')
    nav_xhtml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<!DOCTYPE html>\n'
        '<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="es" lang="es">\n'
        '<head><title>Índice</title><meta charset="utf-8"/><link rel="stylesheet" type="text/css" href="styles.css"/></head>\n'
        '<body>\n'
        '  <nav epub:type="toc" id="toc">\n'
        '    <h1>Índice General</h1>\n'
        '    <ol>\n'
        + "\n".join(nav_items)
        + "\n    </ol>\n"
        '  </nav>\n'
        '</body>\n'
        '</html>\n'
    )
    ET.fromstring(nav_xhtml.encode("utf-8"))

    # 5. Legacy EPUB 2 toc.ncx (for older Kindle / Send-to-Kindle compatibility)
    ncx_points = []
    play_order = 1
    for fid, fname, title, _ in xhtml_files:
        if fid == "cover":
            continue
        ncx_points.append(
            f'    <navPoint id="np-{play_order}" playOrder="{play_order}">'
            f'<navLabel><text>{html.escape(title)}</text></navLabel>'
            f'<content src="{fname}"/></navPoint>'
        )
        play_order += 1
    toc_ncx = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">\n'
        "  <head>\n"
        f'    <meta name="dtb:uid" content="{BOOK_ID}"/>\n'
        '    <meta name="dtb:depth" content="1"/>\n'
        '    <meta name="dtb:totalPageCount" content="0"/>\n'
        '    <meta name="dtb:maxPageNumber" content="0"/>\n'
        "  </head>\n"
        f"  <docTitle><text>{html.escape(BOOK_TITLE)}</text></docTitle>\n"
        "  <navMap>\n"
        + "\n".join(ncx_points)
        + "\n  </navMap>\n"
        "</ncx>\n"
    )
    ET.fromstring(toc_ncx.encode("utf-8"))

    # 6. content.opf (EPUB 3 package document)
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_lines = [
        '    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>',
        '    <item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>',
        '    <item id="css" href="styles.css" media-type="text/css"/>',
    ]
    spine_lines = []
    for fid, fname, _, _ in xhtml_files:
        manifest_lines.append(f'    <item id="{fid}" href="{fname}" media-type="application/xhtml+xml"/>')
        spine_lines.append(f'    <itemref idref="{fid}"/>')

    # Verify all referenced images exist on disk and add to manifest
    image_disk_map: dict[str, Path] = {}
    for idx, img_rel in enumerate(sorted(used_images), start=1):
        sub = img_rel.replace("images/", "")
        disk_path = BASE_DIR / "assets" / sub
        if not disk_path.exists():
            raise FileNotFoundError(f"Referenced image missing: {disk_path}")
        image_disk_map[img_rel] = disk_path
        props = ' properties="cover-image"' if img_rel == "images/diagrams/cover.png" else ""
        manifest_lines.append(f'    <item id="img_{idx}" href="{img_rel}" media-type="image/png"{props}/>')

    content_opf = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="BookId" xml:lang="es">\n'
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n'
        f'    <dc:identifier id="BookId">{BOOK_ID}</dc:identifier>\n'
        f'    <dc:title>{html.escape(BOOK_TITLE)}</dc:title>\n'
        f'    <dc:creator>{html.escape(BOOK_AUTHOR)}</dc:creator>\n'
        f'    <dc:language>{BOOK_LANG}</dc:language>\n'
        f'    <meta property="dcterms:modified">{modified}</meta>\n'
        '    <meta name="cover" content="img_1"/>\n'
        '  </metadata>\n'
        '  <manifest>\n'
        + "\n".join(manifest_lines)
        + "\n  </manifest>\n"
        '  <spine toc="ncx">\n'
        + "\n".join(spine_lines)
        + "\n  </spine>\n"
        "</package>\n"
    )
    ET.fromstring(content_opf.encode("utf-8"))

    container_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        '  <rootfiles>\n'
        '    <rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>\n'
        '  </rootfiles>\n'
        '</container>\n'
    )

    # 7. Write EPUB zip archive (mimetype MUST be first and stored uncompressed)
    OUT_EPUB.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_EPUB, "w") as zf:
        zf.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr("META-INF/container.xml", container_xml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/content.opf", content_opf, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/toc.ncx", toc_ncx, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/nav.xhtml", nav_xhtml, compress_type=zipfile.ZIP_DEFLATED)
        zf.writestr("OEBPS/styles.css", CSS, compress_type=zipfile.ZIP_DEFLATED)
        for fname, xhtml_str in rendered_pages.items():
            zf.writestr(f"OEBPS/{fname}", xhtml_str, compress_type=zipfile.ZIP_DEFLATED)
        for img_rel, disk_path in image_disk_map.items():
            zf.write(disk_path, arcname=f"OEBPS/{img_rel}", compress_type=zipfile.ZIP_DEFLATED)

    size_mb = OUT_EPUB.stat().st_size / (1024 * 1024)
    print(f"EPUB compiled successfully: {OUT_EPUB}")
    print(f"Total words across chapters/appendices: {total_words:,}")
    print(f"Total XHTML documents: {len(rendered_pages) + 1}")
    print(f"Total embedded PNG assets (cover + diagrams + equations): {len(image_disk_map)}")
    print(f"EPUB file size: {size_mb:.2f} MB")


if __name__ == "__main__":
    build()
