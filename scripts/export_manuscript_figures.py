#!/usr/bin/env python3
"""Export every numbered main and supplementary figure as a standalone PDF."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import shutil
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image
from pypdf import PdfReader
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas


WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
DRAWING = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
OFFICE_REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PACKAGE_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
PDF_DPI = 300


@dataclass(frozen=True)
class FigureSource:
    label: str
    document: Path
    media_target: str
    payload: bytes


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def document_images(document_path: Path) -> list[tuple[str, bytes]]:
    with ZipFile(document_path) as archive:
        document = ET.fromstring(archive.read("word/document.xml"))
        relationships = ET.fromstring(archive.read("word/_rels/document.xml.rels"))
        targets = {
            relationship.attrib["Id"]: relationship.attrib["Target"]
            for relationship in relationships.findall(f"{PACKAGE_REL}Relationship")
        }

        body = document.find(f"{WORD}body")
        if body is None:
            raise ValueError(f"DOCX has no document body: {document_path}")

        ordered_targets: list[str] = []
        for blip in body.iter(f"{DRAWING}blip"):
            relationship_id = blip.attrib.get(f"{OFFICE_REL}embed")
            target = targets.get(relationship_id or "")
            if target and target.startswith("media/"):
                ordered_targets.append(target)

        return [
            (target, archive.read(f"word/{target}")) for target in ordered_targets
        ]


def numbered_sources(
    document_path: Path, *, prefix: str, expected_count: int
) -> list[FigureSource]:
    images = document_images(document_path)
    if len(images) < expected_count:
        raise ValueError(
            f"Expected at least {expected_count} body images in {document_path}, "
            f"found {len(images)}"
        )

    selected = images[:expected_count]
    labels = [f"{prefix}{number}" for number in range(1, expected_count + 1)]
    sources = [
        FigureSource(label, document_path, target, payload)
        for label, (target, payload) in zip(labels, selected, strict=True)
    ]
    if len({source.media_target for source in sources}) != expected_count:
        raise ValueError(f"Numbered figures reuse embedded media in {document_path}")
    return sources


def fix_main_figure_3a_label(payload: bytes) -> bytes:
    """Correct panel A's fourth x-axis label in the pinned Figure 3 art.

    The source art labels the fourth group "Recurrent direct haplotype"; the
    group plots the recurrent inverted class. The second group's label carries
    the same "inverted haplotype" line in the same font, so that line is copied
    over the fourth group's second line, centered on the fourth column. Pixel
    coordinates are fixed to the sha256-pinned art, which the caller verifies
    before invoking this function.
    """
    with Image.open(io.BytesIO(payload)) as image:
        art = np.array(image.convert("RGB"))
    line_band = np.array(Image.fromarray(art).convert("L"))[459:476, :] < 128
    ink = line_band.sum(axis=0)
    if not (ink[539:667].sum() > 0 and ink[516:538].sum() == 0):
        raise ValueError("Figure 3A label text is not at the pinned coordinates")
    donor = art[456:480, 221:373].copy()
    art[456:480, 520:686] = 255
    x_start = round((539 + 666) / 2 - donor.shape[1] / 2)
    art[456:480, x_start : x_start + donor.shape[1]] = donor
    corrected = io.BytesIO()
    Image.fromarray(art).save(corrected, format="PNG")
    return corrected.getvalue()


# For each label: its box in the art and whether the text runs bottom to top
# (the box is then turned clockwise so the text reads left to right), the last
# column before the "c", the first blank column after it, the last column the
# label reaches, and where the top-left corner of panel A's "C" box
# (art[184:207, 4:29], turned the same way) lands, in subpixel frame units.
MAIN_FIGURE_3_CHR_LABELS = (
    # panel C title, "8p23.1 (chr8:7.3–12.6 Mb)"
    ((527, 557, 150, 650), False, 168, 183, 393, (2.023, 167.072)),
    # panel D title, "12q13.11 (chr12:46.90–46.92 Mb)"
    ((527, 557, 830, 1350), False, 182, 197, 469, (1.743, 180.721)),
    # panel C y-axis label, "chr8_9403846_T_A."
    ((560, 990, 34, 61), True, 88, 107, 343, (0.974, 90.897)),
    # panel D y-axis label, "chr12:46901666"
    ((560, 990, 753, 780), True, 114, 132, 319, (1.643, 116.381)),
)
CHR_C_ADVANCE_GAIN_PX = 6
PANEL_CD_TEXT_GRAY = 30.0


def fix_main_figure_3cd_chr_labels(payload: bytes) -> bytes:
    """Capitalize "chr" as "Chr" in the panel C and D titles and y-axis labels.

    The pinned art writes the chromosome prefix in lower case in four places:
    both panel titles and the second line of both y-axis labels. Panels C and D
    contain no capital C, but panel A's y-axis label ("Proportion of identical
    CDS pairs") is set in the same typeface at the same size: its "c" matches
    each panel C/D "c" after a subpixel shift and a change of ink from black
    to the panels' dark gray. So the "C" of "CDS" is reused. In each label the
    "c" is erased, the characters after it move by 6 px (the extra advance
    width of "C" over "c" at this size; for the rotated y-axis labels this is
    upward), and the "C" is drawn at the erased letter's pen position, shifted
    by the same subpixel offset that aligns panel A's "c" with the erased one.
    Everything else is left as it was. Pixel coordinates are fixed to the
    sha256-pinned art, which the caller verifies before invoking this function.
    """
    from scipy import ndimage

    with Image.open(io.BytesIO(payload)) as image:
        art = np.array(image.convert("RGB")).astype(float)

    def upright(box, rotated):
        y0, y1, x0, x1 = box
        frame = art[y0:y1, x0:x1]
        return np.rot90(frame, k=-1).copy() if rotated else frame.copy()

    donor_gray = np.rot90(art[184:207, 4:29].mean(axis=2), k=-1)
    coverage = 1.0 - donor_gray / 255.0
    if not (
        coverage.max() > 0.99
        and coverage[:, [0, -1]].max() < 0.01
        and coverage[[0, -1], :].max() < 0.01
    ):
        raise ValueError("Figure 3A donor glyph is not at the pinned coordinates")

    gain = CHR_C_ADVANCE_GAIN_PX
    for box, rotated, left, right, end, (row, col) in MAIN_FIGURE_3_CHR_LABELS:
        frame = upright(box, rotated)
        ink = 255.0 - frame.min(axis=2)
        if not (
            ink[:, right].max() < 8
            and ink[:, left + 1 : right].max() > 200
            and ink[:, end + 1 : end + 1 + gain].max() < 8
        ):
            raise ValueError("Figure 3C/3D label text is not at the pinned coordinates")

        edited = frame.copy()
        edited[:, right + gain : end + 1 + gain] = frame[:, right : end + 1]
        edited[:, left + 1 : right + gain] = frame[:, right : right + 1]

        whole_row, whole_col = int(np.floor(row)), int(np.floor(col))
        canvas = np.zeros(frame.shape[:2])
        height, width = coverage.shape
        canvas[whole_row : whole_row + height, whole_col : whole_col + width] = coverage
        alpha = ndimage.shift(
            canvas, (row - whole_row, col - whole_col), order=3, mode="constant"
        )
        alpha = np.clip(alpha, 0.0, 1.0)
        alpha[:, : left + 1] = 0.0
        alpha[:, right + gain :] = 0.0
        alpha = alpha[:, :, None]
        edited = edited * (1.0 - alpha) + PANEL_CD_TEXT_GRAY * alpha

        y0, y1, x0, x1 = box
        art[y0:y1, x0:x1] = np.rot90(edited, k=1) if rotated else edited

    corrected = io.BytesIO()
    Image.fromarray(np.rint(art).clip(0, 255).astype(np.uint8)).save(
        corrected, format="PNG"
    )
    return corrected.getvalue()


def write_pdf(source: FigureSource, destination: Path) -> tuple[int, int]:
    suffix = Path(source.media_target).suffix.lower()
    if suffix not in SUPPORTED_IMAGE_SUFFIXES:
        raise ValueError(
            f"Unsupported embedded image type for Figure {source.label}: {suffix}"
        )

    with Image.open(io.BytesIO(source.payload)) as image:
        image.verify()
    with Image.open(io.BytesIO(source.payload)) as image:
        width_px, height_px = image.size

    width_points = width_px * 72 / PDF_DPI
    height_points = height_px * 72 / PDF_DPI
    pdf = canvas.Canvas(
        str(destination),
        pagesize=(width_points, height_points),
        pageCompression=1,
    )
    pdf.drawImage(
        ImageReader(io.BytesIO(source.payload)),
        0,
        0,
        width=width_points,
        height=height_points,
        preserveAspectRatio=True,
        anchor="c",
        mask="auto",
    )
    pdf.showPage()
    pdf.save()

    pages = PdfReader(destination).pages
    if len(pages) != 1:
        raise ValueError(f"Figure PDF is not one page: {destination}")
    return width_px, height_px


def export(
    main_document: Path,
    supplementary_document: Path,
    output_dir: Path,
    supplementary_count: int,
    expected_base_main_figure_3_sha256: str,
) -> None:
    sources = numbered_sources(main_document, prefix="", expected_count=4)
    observed_figure_3_sha256 = hashlib.sha256(sources[2].payload).hexdigest()
    if observed_figure_3_sha256 != expected_base_main_figure_3_sha256:
        raise ValueError(
            "Base Main Figure 3 does not match the pinned A/C/D source: "
            f"expected {expected_base_main_figure_3_sha256}, "
            f"observed {observed_figure_3_sha256}"
        )
    sources[2] = FigureSource(
        sources[2].label,
        sources[2].document,
        sources[2].media_target,
        fix_main_figure_3cd_chr_labels(fix_main_figure_3a_label(sources[2].payload)),
    )
    sources.extend(
        numbered_sources(
            supplementary_document,
            prefix="S",
            expected_count=supplementary_count,
        )
    )

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    manifest_path = output_dir / "manifest.tsv"
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(
            (
                "figure",
                "pdf",
                "source_document",
                "source_document_sha256",
                "source_media",
                "width_px",
                "height_px",
            )
        )
        document_hashes = {
            main_document: sha256(main_document),
            supplementary_document: sha256(supplementary_document),
        }
        for source in sources:
            pdf_path = output_dir / f"Figure_{source.label}.pdf"
            width_px, height_px = write_pdf(source, pdf_path)
            writer.writerow(
                (
                    source.label,
                    pdf_path.name,
                    source.document.name,
                    document_hashes[source.document],
                    source.media_target,
                    width_px,
                    height_px,
                )
            )

    expected_names = {
        *(f"Figure_{number}.pdf" for number in range(1, 5)),
        *(f"Figure_S{number}.pdf" for number in range(1, supplementary_count + 1)),
    }
    actual_names = {path.name for path in output_dir.glob("*.pdf")}
    if actual_names != expected_names:
        raise ValueError(
            f"Figure PDF set mismatch: missing={sorted(expected_names - actual_names)}, "
            f"unexpected={sorted(actual_names - expected_names)}"
        )
    print(
        f"Exported {len(actual_names)} standalone figure PDFs "
        f"(4 main, {supplementary_count} supplementary) to {output_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--supplementary-count", type=int, default=21)
    parser.add_argument("--expected-base-main-figure-3-sha256", required=True)
    args = parser.parse_args()
    export(
        args.main,
        args.supplement,
        args.output_dir,
        args.supplementary_count,
        args.expected_base_main_figure_3_sha256,
    )


if __name__ == "__main__":
    main()
