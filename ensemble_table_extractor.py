"""Ensemble PDF table extractor.

Modes:
  - auto    : use pdfplumber when the PDF has extractable text; otherwise fall back to Azure.
  - plumber : force pdfplumber.
  - azure   : force Azure Document Intelligence.
  - hybrid  : run both and return only the tables confirmed by both via fuzzy matching.
"""
import argparse
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import List, Optional

import pdfplumber
import pandas as pd

from pdf_plumber_test import (
    TableExtractionError,
    extract_pdf_as_dataframes,
    write_dataframes,
)
from azure_doc_intel_test import (
    AzureExtractionError,
    extract_tables as azure_extract_tables,
    load_env,
)


@dataclass
class TableResult:
    df: pd.DataFrame
    source: str            # "pdfplumber" | "azure" | "both"
    confidence: float      # similarity score for "both"; 1.0 otherwise
    page: Optional[int]


def is_parseable(pdf_path, min_chars_per_page=40):
    try:
        pdf_context = pdfplumber.open(pdf_path)
    except FileNotFoundError as exc:
        raise TableExtractionError(f"PDF not found: {pdf_path}") from exc
    except Exception as exc:
        raise TableExtractionError(f"Failed to open PDF '{pdf_path}': {exc}") from exc
    with pdf_context as pdf:
        if not pdf.pages:
            return False
        total_chars = 0
        for page_number, page in enumerate(pdf.pages, start=1):
            try:
                total_chars += len((page.extract_text() or "").strip())
            except Exception as exc:
                print(f"[warn] parseability: skipping page {page_number} ({exc})", file=sys.stderr)
        return total_chars / len(pdf.pages) >= min_chars_per_page


def _page(df):
    if "page" in df.columns and len(df) > 0:
        value = df["page"].iloc[0]
        try:
            return int(value)
        except (TypeError, ValueError):
            return value
    return None


def _flatten(df):
    meta = {"page", "table_index"}
    cols = [c for c in df.columns if c not in meta]
    values = [str(v).strip() for v in df[cols].to_numpy().flatten() if v is not None and str(v).strip()]
    values.extend(str(c).strip() for c in cols)
    return " | ".join(values).lower()


def _similarity(a, b):
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def _wrap(frames, source):
    return [TableResult(df=df, source=source, confidence=1.0, page=_page(df)) for df in frames]


def fuzzy_match(plumber_frames, azure_frames, threshold=0.7):
    plumber_keys = [_flatten(df) for df in plumber_frames]
    azure_keys = [_flatten(df) for df in azure_frames]
    used_azure = set()
    results: List[TableResult] = []

    for p_df, p_key in zip(plumber_frames, plumber_keys):
        best_idx, best_score = -1, 0.0
        for a_idx, (a_df, a_key) in enumerate(zip(azure_frames, azure_keys)):
            if a_idx in used_azure:
                continue
            p_page, a_page = _page(p_df), _page(a_df)
            if p_page is not None and a_page is not None and p_page != a_page:
                continue
            score = _similarity(p_key, a_key)
            if score > best_score:
                best_idx, best_score = a_idx, score
        if best_idx >= 0 and best_score >= threshold:
            used_azure.add(best_idx)
            a_df = azure_frames[best_idx]
            results.append(TableResult(df=a_df, source="both", confidence=best_score, page=_page(a_df)))
        else:
            results.append(TableResult(df=p_df, source="pdfplumber", confidence=1.0, page=_page(p_df)))

    for a_idx, a_df in enumerate(azure_frames):
        if a_idx not in used_azure:
            results.append(TableResult(df=a_df, source="azure", confidence=1.0, page=_page(a_df)))

    return results


def extract(pdf_path, mode="auto", hybrid_threshold=0.7, only_confident=True):
    load_env()
    if mode == "plumber":
        return _wrap(extract_pdf_as_dataframes(pdf_path, adaptive=True), "pdfplumber")
    if mode == "azure":
        return _wrap(azure_extract_tables(pdf_path), "azure")
    if mode == "auto":
        if is_parseable(pdf_path):
            print("[auto] PDF is text-based — using pdfplumber.")
            try:
                return _wrap(extract_pdf_as_dataframes(pdf_path, adaptive=True), "pdfplumber")
            except TableExtractionError as exc:
                print(f"[auto] pdfplumber failed ({exc}); falling back to Azure.", file=sys.stderr)
        else:
            print("[auto] PDF appears scanned/image-only — falling back to Azure.")
        return _wrap(azure_extract_tables(pdf_path), "azure")
    if mode == "hybrid":
        try:
            plumber_frames = extract_pdf_as_dataframes(pdf_path, adaptive=True)
        except TableExtractionError as exc:
            raise TableExtractionError(f"Hybrid mode requires pdfplumber to succeed: {exc}") from exc
        try:
            azure_frames = azure_extract_tables(pdf_path)
        except AzureExtractionError as exc:
            raise TableExtractionError(f"Hybrid mode requires Azure to succeed: {exc}") from exc
        matches = fuzzy_match(plumber_frames, azure_frames, threshold=hybrid_threshold)
        if only_confident:
            return [m for m in matches if m.source == "both"]
        return matches
    raise ValueError(f"Unknown mode: {mode}")


class TableExtractor:
    """Minimal facade for PDF parsing and table extraction.

    Example:
        extractor = TableExtractor(mode="hybrid", hybrid_threshold=0.75)
        results = extractor.extract("report.pdf")
        extractor.save(results, "out/")
    """

    def __init__(self, mode="auto", hybrid_threshold=0.7, only_confident=True):
        if mode not in {"auto", "plumber", "azure", "hybrid"}:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.hybrid_threshold = hybrid_threshold
        self.only_confident = only_confident

    def extract(self, pdf_path):
        return extract(
            pdf_path,
            mode=self.mode,
            hybrid_threshold=self.hybrid_threshold,
            only_confident=self.only_confident,
        )

    def save(self, results, output_dir):
        return write_dataframes([r.df for r in results], output_dir)

    def extract_to(self, pdf_path, output_dir):
        results = self.extract(pdf_path)
        if results:
            self.save(results, output_dir)
        return results


def _print(results):
    if not results:
        print("No tables detected.")
        return
    for i, r in enumerate(results, start=1):
        print(f"\nTable {i} [source={r.source}, confidence={r.confidence:.2f}, page={r.page}]")
        print(r.df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", help="Path to the PDF file")
    parser.add_argument("--mode", choices=["auto", "plumber", "azure", "hybrid"], default="auto")
    parser.add_argument("--output-dir", default="extracted_tables_ensemble")
    parser.add_argument("--hybrid-threshold", type=float, default=0.7,
                        help="Minimum similarity [0..1] required to accept a hybrid match")
    parser.add_argument("--include-unmatched", action="store_true",
                        help="In hybrid mode, also include tables found by only one extractor")
    args = parser.parse_args()

    extractor = TableExtractor(
        mode=args.mode,
        hybrid_threshold=args.hybrid_threshold,
        only_confident=not args.include_unmatched,
    )
    try:
        results = extractor.extract(args.pdf)
        _print(results)
        if results:
            for path in extractor.save(results, args.output_dir):
                print(f"Wrote {path}")
    except TableExtractionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
