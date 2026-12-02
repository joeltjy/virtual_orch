# marker_pdf.py developed by Bob Tianqi Wei

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4, LETTER
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import getAscentDescent, stringWidth
from reportlab.pdfgen.canvas import Canvas


PAPER_SIZES = {"US Letter": LETTER, "A4": A4}
GRID_GAP = 3 * mm
CUT_GAP = 1 * mm
FRAME_EXTENSION = (GRID_GAP - CUT_GAP) / 2


def marker_dimensions(size, cells):
    # Keep the original grid pitch while extending the colour into the gutters.
    inset = size / cells * 4 / 3
    return inset, size + 2 * inset


def layout_markers(markers, page_size, dictionary):
    margin = 12 * mm
    width, height = page_size
    cells = dictionary.markerSize + 2
    pages = [[]]
    left, top, row_height = margin, height - margin, 0

    for index, (id_text, label, colour, size_text) in enumerate(markers, start=1):
        try:
            marker_id = int(id_text)
            size_mm = float(size_text)
        except ValueError:
            raise ValueError(f"Row {index}: enter a whole-number ID and a size in mm.") from None
        if not 0 <= marker_id < len(dictionary.bytesList):
            raise ValueError(f"Row {index}: ID must be from 0 to {len(dictionary.bytesList) - 1}.")
        if not math.isfinite(size_mm) or size_mm <= 0:
            raise ValueError(f"Row {index}: size must be greater than 0 mm.")

        size = size_mm * mm
        inset, item_width = marker_dimensions(size, cells)
        item_height = item_width
        if item_width > width - 2 * margin or item_height > height - 2 * margin:
            raise ValueError(f"Row {index}: marker and white margin do not fit on this paper.")

        if left + item_width > width - margin:
            left, top, row_height = margin, top - row_height - GRID_GAP, 0
        if top - item_height < margin:
            pages.append([])
            left, top, row_height = margin, height - margin, 0

        center_x = left + item_width / 2
        marker_bottom = top - inset - size
        pages[-1].append((marker_id, size, center_x, marker_bottom, label, colour))
        left += item_width + GRID_GAP
        row_height = max(row_height, item_height)

    if not pages[0]:
        raise ValueError("Add at least one marker.")
    return pages


def write_pdf(path, page_size, dictionary, pages):
    cells = dictionary.markerSize + 2
    font_size = min(size for page in pages for _, size, *_ in page) / max(
        stringWidth(label, "Helvetica", 1) for page in pages for _, _, _, _, label, _ in page
    )
    ascent, descent = getAscentDescent("Helvetica", font_size)
    with TemporaryDirectory(dir=path.parent) as folder:
        temporary_pdf = Path(folder) / "markers.pdf"
        pdf = Canvas(str(temporary_pdf), pagesize=page_size, pdfVersion=(1, 7))
        pdf.setTitle("ArUco Markers")
        pdf.setViewerPreference("PrintScaling", "None")
        for page in pages:
            pdf.setFont("Helvetica", font_size)
            for marker_id, size, center_x, bottom, label, colour in page:
                left = center_x - size / 2
                cell_size = size / cells
                grid = cv2.aruco.generateImageMarker(dictionary, marker_id, cells)
                inset, item_width = marker_dimensions(size, cells)
                frame = inset + FRAME_EXTENSION
                colour = HexColor("#" + colour)
                pdf.setFillColor(colour)
                card_size = item_width + 2 * FRAME_EXTENSION
                pdf.rect(left - frame, bottom - frame, card_size, card_size, stroke=0, fill=1)
                quiet_zone = cell_size / 2
                pdf.setFillColorRGB(1, 1, 1)
                pdf.rect(left - quiet_zone, bottom - quiet_zone,
                         size + 2 * quiet_zone, size + 2 * quiet_zone, stroke=0, fill=1)
                pdf.setFillColorRGB(0, 0, 0)
                pdf.rect(left, bottom, size, size, stroke=0, fill=1)
                white_cells = pdf.beginPath()
                for row, col in zip(*grid.nonzero()):
                    x = left + col * cell_size
                    y = bottom + (cells - row - 1) * cell_size
                    white_cells.rect(x, y, cell_size, cell_size)
                pdf.setFillColorRGB(1, 1, 1)
                pdf.drawPath(white_cells, stroke=0, fill=1)
                brightness = 0.299 * colour.red + 0.587 * colour.green + 0.114 * colour.blue
                ink = 0 if brightness >= 0.5 else 1
                pdf.setFillColorRGB(ink, ink, ink)
                label_y = bottom - (frame + quiet_zone + ascent + descent) / 2
                pdf.drawCentredString(center_x, label_y, label)
            pdf.showPage()
        pdf.save()
        temporary_pdf.replace(path)
