#!/usr/bin/env python3
"""Extract handwritten patient summaries from a scanned PDF into a JS payload.

This script uses macOS Vision OCR via a tiny compiled Swift helper, because the
source PDF is image-based and handwriting-aware OCR performs better there than
with plain PDF text extraction.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import pypdfium2 as pdfium


OCR_SWIFT = r"""
import Foundation
import Vision
import AppKit

if CommandLine.arguments.count < 2 { fatalError("need path") }
let path = CommandLine.arguments[1]
let url = URL(fileURLWithPath: path)
guard let img = NSImage(contentsOf: url) else { fatalError("no img") }
var rect = CGRect(origin: .zero, size: img.size)
guard let cg = img.cgImage(forProposedRect: &rect, context: nil, hints: nil) else { fatalError("no cg") }
let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true
if #available(macOS 13.0, *) {
    request.automaticallyDetectsLanguage = true
    request.recognitionLanguages = ["es-MX", "es-ES", "en-US"]
    request.revision = VNRecognizeTextRequestRevision3
}
let handler = VNImageRequestHandler(cgImage: cg, options: [:])
try handler.perform([request])
let observations = request.results ?? []
for obs in observations {
    guard let cand = obs.topCandidates(1).first else { continue }
    let b = obs.boundingBox
    let txt = cand.string.replacingOccurrences(of: "\n", with: " ").replacingOccurrences(of: "\t", with: " ")
    print(String(format: "%.5f\t%.5f\t%.5f\t%.5f\t%@", b.minX, b.minY, b.maxX, b.maxY, txt))
}
"""


REGIONS = {
    "bed": (0.00, 0.86, 0.19, 1.00),
    "name": (0.19, 0.90, 1.00, 0.98),
    "agefi": (0.19, 0.86, 1.00, 0.92),
    "dx": (0.00, 0.82, 1.00, 0.87),
    "labs": (0.00, 0.44, 0.67, 0.82),
    "app": (0.67, 0.72, 1.00, 0.82),
    "pa": (0.67, 0.60, 1.00, 0.72),
    "qx": (0.67, 0.43, 1.00, 0.60),
    "imagen": (0.00, 0.24, 0.34, 0.43),
    "ic": (0.34, 0.24, 0.67, 0.43),
    "cultivos": (0.67, 0.24, 1.00, 0.43),
    "pendientes": (0.00, 0.00, 0.34, 0.24),
    "entrega": (0.34, 0.00, 0.67, 0.24),
    "pase": (0.67, 0.00, 1.00, 0.24),
}

IGNORE_TOKENS = {
    "app",
    "cama",
    "coma",
    "cana",
    "cultivos",
    "dx",
    "edad",
    "entrega",
    "fi",
    "ic",
    "imagen",
    "labs",
    "mombre",
    "nombre",
    "nomore",
    "nomiobre",
    "nomiore",
    "pa",
    "pendientes",
    "pose matulino",
    "pose matutino",
    "qx",
    "sombre",
}

PAGE_FIXES = {
    10: {"name": "Jose Eduardo Perez Saucedo"},
    15: {"bed": "159", "name": "Elodio Ramirez Ramirez"},
    17: {"name": "Reymundo"},
    18: {"bed": "162"},
    27: {"bed": "171", "name": "Sergio Oswaldo"},
    31: {"bed": "175", "name": "Rocio Guadalupe Martinez Rivera"},
    32: {"bed": "176"},
    33: {"bed": "177", "name": "Antonio Murillo Ortiz"},
    37: {"bed": "3-181", "name": "Martinez Garcia Arcelia"},
    38: {"bed": "182"},
    40: {"bed": "184"},
    41: {"bed": "185", "name": "Oswaldo Banderas Colchado"},
    49: {"bed": "4-235", "name": "San Juana Torres Mesa"},
    50: {"name": "Rocha Lozano Jose de Jesus"},
}
SKIP_PAGES = {20, 40}

MEANINGFUL_KEYS = (
    "name",
    "dx",
    "app",
    "pa",
    "qx",
    "imagen",
    "ic",
    "cultivos",
    "pendientes",
    "entrega",
    "pase",
    "labs_raw",
)


def ensure_ocr_binary(bin_path: Path) -> None:
    if bin_path.exists():
        return
    swift_path = bin_path.with_suffix(".swift")
    swift_path.write_text(OCR_SWIFT, encoding="utf-8")
    subprocess.run(["swiftc", str(swift_path), "-o", str(bin_path)], check=True)


def clean_fragment(text: str) -> str:
    text = text.replace("\u200e", " ")
    text = text.replace("•", " ")
    text = text.replace("·", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"^[\W_]+|[\W_]+$", "", text)
    if not text:
        return ""
    low = text.lower().strip(" :.")
    if low in IGNORE_TOKENS:
        return ""
    return text


def parse_ocr_output(raw: str) -> list[dict]:
    items = []
    for line in raw.splitlines():
        parts = line.split("\t")
        if len(parts) < 5:
            continue
        try:
            x0, y0, x1, y1 = map(float, parts[:4])
        except ValueError:
            continue
        text = "\t".join(parts[4:]).strip()
        items.append(
            {
                "x0": x0,
                "y0": y0,
                "x1": x1,
                "y1": y1,
                "cx": (x0 + x1) / 2,
                "cy": (y0 + y1) / 2,
                "text": text,
            }
        )
    return items


def build_lines(items: list[dict], y_threshold: float = 0.012) -> list[dict]:
    ordered = sorted(items, key=lambda it: (-it["cy"], it["cx"]))
    groups: list[list[dict]] = []
    current: list[dict] = []
    last_y = None
    for item in ordered:
        if last_y is None or abs(item["cy"] - last_y) <= y_threshold:
            current.append(item)
        else:
            groups.append(current)
            current = [item]
        last_y = item["cy"]
    if current:
        groups.append(current)

    lines = []
    for group in groups:
        group.sort(key=lambda it: it["cx"])
        text = " ".join(filter(None, (clean_fragment(it["text"]) for it in group))).strip()
        if not text:
            continue
        lines.append(
            {
                "text": text,
                "x0": min(it["x0"] for it in group),
                "x1": max(it["x1"] for it in group),
                "y0": min(it["y0"] for it in group),
                "y1": max(it["y1"] for it in group),
                "cx": sum(it["cx"] for it in group) / len(group),
                "cy": sum(it["cy"] for it in group) / len(group),
            }
        )
    return lines


def line_in_region(line: dict, region: tuple[float, float, float, float]) -> bool:
    x0, y0, x1, y1 = region
    return x0 <= line["cx"] <= x1 and y0 <= line["cy"] <= y1


def region_text_from_items(items: list[dict], key: str) -> str:
    region = REGIONS[key]
    selected_items = [item for item in items if line_in_region(item, region)]
    selected = [ln["text"] for ln in build_lines(selected_items)]
    selected = [ln for ln in selected if ln]
    return "\n".join(selected).strip()


def clean_name(text: str) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    good = []
    for line in lines:
        line = re.sub(r"\b(FOLOS|FOLIOS|FOLIO|NOMBRE)\b", " ", line, flags=re.IGNORECASE)
        line = re.sub(r"\s+", " ", line).strip()
        if re.search(r"\d", line):
            continue
        if len(line) < 3:
            continue
        good.append(line)
    return " ".join(good).strip()


def clean_bed(text: str) -> str:
    candidates = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if candidates:
        text = max(candidates, key=lambda ln: (len(re.findall(r"\d", ln)), -len(re.sub(r"\d", "", ln))))
    text = text.upper()
    text = re.sub(r"(CAMA|COMA|CANA|CAMA:|COMA:|CANA:)", " ", text)
    text = text.replace("|", "1")
    text = text.replace("I", "1")
    text = text.replace("L", "1")
    text = text.replace("S", "5")
    text = text.replace("O", "0")
    text = text.replace("UC13", "UCI3")
    text = text.replace("VTL", "UCI")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    if "UCI" in text:
        digits = re.findall(r"\d+", text)
        return f"UCI {digits[0]}" if digits else "UCI"
    if "RECU" in text:
        return "RECU"
    digits = re.findall(r"\d+", text)
    if not digits:
        return ""
    joined = "".join(digits)
    if len(joined) == 4 and joined[0] in {"2", "3", "4"}:
        return f"{joined[0]}-{joined[1:]}"
    if len(joined) >= 3:
        return joined[-3:]
    return joined


def apply_page_fixes(record: dict) -> dict:
    fixed = PAGE_FIXES.get(record["page"])
    if not fixed:
        return record
    for key, value in fixed.items():
        if value:
            record[key] = value
    return record


def field_has_meaning(key: str, text: str) -> bool:
    text = (text or "").strip()
    if not text:
        return False
    normalized = re.sub(r"\s+", " ", text).strip().upper()
    if key == "cultivos" and normalized in {"PASE MATUTINO", "PASE MATULINO"}:
        return False
    if key == "pase":
        template_tokens = ["FC", "FR", "DXTX", "URESIS", "SNG", "PRS", "ESTOMA", "SEP", "BALANCE"]
        if not re.search(r"\d", normalized) and sum(tok in normalized for tok in template_tokens) >= 5:
            return False
    if key == "labs_raw":
        lab_pattern = r"\b(?:HB|H6|LEU|LEUCO|PLAQ|PLOG|CR|GLU|BUN|UREA|NEUT|NA|K|CA|MG|PCR|PCT|INR|AST|ALT|BT|BD|FA|GGT)\b.{0,12}?\d"
        return bool(re.search(lab_pattern, normalized))
    letters = re.sub(r"[^A-ZÁÉÍÓÚÑ]+", "", normalized)
    return len(letters) >= 4 or bool(re.search(r"\d", normalized))


def is_useful_record(rec: dict) -> bool:
    has_anchor = bool((rec.get("bed") or "").strip() or (rec.get("name") or "").strip())
    return has_anchor and any(field_has_meaning(key, rec.get(key, "")) for key in MEANINGFUL_KEYS)


def extract_page_record(image_path: Path, ocr_bin: Path, page_no: int) -> dict:
    raw = subprocess.run([str(ocr_bin), str(image_path)], check=True, capture_output=True, text=True).stdout
    items = parse_ocr_output(raw)
    record = {
        "page": page_no,
        "bed": clean_bed(region_text_from_items(items, "bed")),
        "bed_raw": region_text_from_items(items, "bed"),
        "name": clean_name(region_text_from_items(items, "name")),
        "agefi": region_text_from_items(items, "agefi"),
        "dx": region_text_from_items(items, "dx"),
        "app": region_text_from_items(items, "app"),
        "pa": region_text_from_items(items, "pa"),
        "qx": region_text_from_items(items, "qx"),
        "imagen": region_text_from_items(items, "imagen"),
        "ic": region_text_from_items(items, "ic"),
        "cultivos": region_text_from_items(items, "cultivos"),
        "pendientes": region_text_from_items(items, "pendientes"),
        "entrega": region_text_from_items(items, "entrega"),
        "pase": region_text_from_items(items, "pase"),
        "labs_raw": region_text_from_items(items, "labs"),
    }
    if page_no in SKIP_PAGES:
        record.update(
            {
                "name": "",
                "dx": "",
                "app": "",
                "pa": "",
                "qx": "",
                "imagen": "",
                "ic": "",
                "cultivos": "",
                "pendientes": "",
                "entrega": "",
                "pase": "",
                "labs_raw": "",
            }
        )
    return apply_page_fixes(record)


def render_page(pdf: pdfium.PdfDocument, index: int, out_dir: Path, scale: int = 2) -> Path:
    out_path = out_dir / f"page_{index + 1}.png"
    if out_path.exists():
        return out_path
    image = pdf[index].render(scale=scale).to_pil()
    image.save(out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract scanned patient summaries from PDF.")
    parser.add_argument("pdf", type=Path, help="Input PDF path")
    parser.add_argument("--out-js", type=Path, default=Path("resumenes_pdf_import.js"))
    parser.add_argument("--out-json", type=Path, default=Path("tmp_pdf/resumenes_pdf_import.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("tmp_pdf/rendered_pages"))
    args = parser.parse_args()

    pdf_path = args.pdf.expanduser().resolve()
    out_js = args.out_js.expanduser().resolve()
    out_json = args.out_json.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()

    if not pdf_path.exists():
        print(f"PDF no encontrado: {pdf_path}", file=sys.stderr)
        return 1

    cache_dir.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_js.parent.mkdir(parents=True, exist_ok=True)

    ocr_bin = Path("/tmp/pdf_resumenes_ocr_boxes")
    ensure_ocr_binary(ocr_bin)

    pdf = pdfium.PdfDocument(str(pdf_path))
    records = []
    for index in range(len(pdf)):
        image_path = render_page(pdf, index, cache_dir)
        record = extract_page_record(image_path, ocr_bin, index + 1)
        if is_useful_record(record):
            records.append(record)

    out_json.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    out_js.write_text(
        "window.PDF_RESUMENES_IMPORT = " + json.dumps(records, ensure_ascii=False, indent=2) + ";\n",
        encoding="utf-8",
    )
    print(f"Registros extraídos: {len(records)}")
    print(f"JSON: {out_json}")
    print(f"JS: {out_js}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
