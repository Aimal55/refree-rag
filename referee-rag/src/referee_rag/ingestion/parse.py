"""Docling PDF parsing with lightweight structure and page metadata."""

from pathlib import Path
from time import perf_counter

import fitz
from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption


def pdf_layout(pdf_path: Path) -> tuple[int, tuple[float, float], bool]:
    """Return page count, first-page size, and whether the PDF is a spread layout."""

    document = fitz.open(pdf_path)
    page_count = document.page_count
    rect = document[0].rect if page_count else fitz.Rect()
    size = (round(rect.width, 1), round(rect.height, 1))
    document.close()
    return page_count, size, "double" in pdf_path.name.lower() or page_count * 2 >= 220


def split_spread_pdf(pdf_path: Path, output_dir: Path) -> list[tuple[Path, int, str]]:
    """Split a spread PDF into left/right page parts in reading order."""

    output_dir.mkdir(parents=True, exist_ok=True)
    source = fitz.open(pdf_path)
    parts: list[tuple[Path, int, str]] = []
    for page_index in range(source.page_count):
        rect = source[page_index].rect
        midpoint = rect.width / 2
        for side, clip in (
            ("left", fitz.Rect(rect.x0, rect.y0, midpoint, rect.y1)),
            ("right", fitz.Rect(midpoint, rect.y0, rect.x1, rect.y1)),
        ):
            destination = fitz.open()
            destination.insert_pdf(source, from_page=page_index, to_page=page_index)
            destination[0].set_cropbox(clip)
            part_path = output_dir / f"page_{page_index + 1:03d}_{side}.pdf"
            destination.save(part_path)
            destination.close()
            parts.append((part_path, page_index + 1, side))
    source.close()
    return parts


def build_converter() -> DocumentConverter:
    """Build a CPU-only converter without image enrichment."""

    pipeline = PdfPipelineOptions()
    pipeline.accelerator_options = AcceleratorOptions(num_threads=4, device=AcceleratorDevice.CPU)
    pipeline.do_picture_classification = False
    pipeline.do_picture_description = False
    pipeline.generate_page_images = False
    pipeline.generate_picture_images = False
    pipeline.generate_table_images = False
    pipeline.do_table_structure = True
    pipeline.do_ocr = True
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline)},
        show_progress=True,
    )


def structure_dump(document: object) -> str:
    """Export a compact element, heading, page, and text structure list."""

    lines: list[str] = []
    iterate_items = getattr(document, "iterate_items", None)
    if not callable(iterate_items):
        return "<structure unavailable>\n"
    for item, level in iterate_items():
        text = str(getattr(item, "text", "")).replace("\n", " ")[:80]
        page_numbers = sorted({
            int(provenance.page_no)
            for provenance in (getattr(item, "prov", []) or [])
            if getattr(provenance, "page_no", None) is not None
        })
        lines.append(
            f"type={type(item).__name__} level={getattr(item, 'level', '') or level} "
            f"page={','.join(map(str, page_numbers)) or '-'} text={text}"
        )
    return "\n".join(lines) + "\n"


def parse_pdf(
    pdf_path: Path,
    output_id: str,
    processed_dir: Path = Path("data/processed"),
) -> tuple[str, float, bool]:
    """Parse one PDF and save markdown plus a lightweight structure dump."""

    processed_dir.mkdir(parents=True, exist_ok=True)
    page_count, size, spread = pdf_layout(pdf_path)
    converter = build_converter()
    parts: list[tuple[Path, int, str]] = [(pdf_path, 0, "whole")]
    split_dir: Path | None = None
    if spread:
        split_dir = processed_dir / f"{output_id}_split"
        parts = split_spread_pdf(pdf_path, split_dir)

    markdown_parts: list[str] = []
    started = perf_counter()
    for part_path, page_number, side in parts:
        try:
            document = converter.convert(str(part_path)).document
            text = document.export_to_markdown()
        except Exception as exc:
            text = ""
            if split_dir is not None:
                source = fitz.open(pdf_path)
                page = source[page_number - 1]
                rect = page.rect
                clip = (
                    fitz.Rect(rect.x0, rect.y0, rect.width / 2, rect.y1)
                    if side == "left"
                    else fitz.Rect(rect.width / 2, rect.y0, rect.x1, rect.y1)
                )
                text = page.get_text("text", clip=clip)
                source.close()
            else:
                source = fitz.open(pdf_path)
                text = "\n".join(page.get_text("text") for page in source)
                source.close()
                print(f"Docling failed for {pdf_path.name}; PyMuPDF fallback used: {exc}")
        marker = f"\n\n<!-- page:{page_number} side:{side} -->\n\n" if spread else f"\n\n<!-- page:{page_number} -->\n\n"
        markdown_parts.append(marker + text.strip())

    elapsed = perf_counter() - started
    markdown = "\n".join(markdown_parts).strip() + "\n"
    (processed_dir / f"{output_id}.md").write_text(markdown, encoding="utf-8")
    (processed_dir / f"{output_id}.structure.txt").write_text(
        f"source={pdf_path.name}\npages={page_count}\nsize={size}\nspread={spread}\n",
        encoding="utf-8",
    )
    return markdown, elapsed, spread
