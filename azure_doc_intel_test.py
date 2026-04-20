import os
import sys
from pathlib import Path

import pandas as pd
from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.ai.documentintelligence.models import AnalyzeDocumentRequest
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    ServiceRequestError,
)

from pdf_plumber_test import (
    TableExtractionError,
    cast_numeric_columns,
    normalize_cell,
    write_dataframes,
)

LAYOUT_MODEL = "prebuilt-layout"


class AzureExtractionError(TableExtractionError):
    """Raised when the Azure Document Intelligence pipeline fails."""


def load_env(env_path=".env"):
    path = Path(env_path)
    if not path.exists():
        return
    try:
        content = path.read_text()
    except OSError as exc:
        print(f"[warn] could not read '{path}': {exc}", file=sys.stderr)
        return
    for raw in content.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def create_client(endpoint=None, api_key=None):
    endpoint = endpoint or os.environ.get("DOC_INTEL_ENDPOINT")
    api_key = api_key or os.environ.get("DOC_INTEL_API_KEY")
    if not endpoint or not api_key:
        raise AzureExtractionError(
            "Missing DOC_INTEL_ENDPOINT or DOC_INTEL_API_KEY. "
            "Set them in the environment or in a .env file."
        )
    try:
        return DocumentIntelligenceClient(
            endpoint=endpoint,
            credential=AzureKeyCredential(api_key),
        )
    except ValueError as exc:
        raise AzureExtractionError(f"Invalid Azure endpoint or credentials: {exc}") from exc


def analyze_pdf(client, file_path):
    try:
        with open(file_path, "rb") as fp:
            payload = fp.read()
    except FileNotFoundError as exc:
        raise AzureExtractionError(f"PDF not found: {file_path}") from exc
    except OSError as exc:
        raise AzureExtractionError(f"Failed to read '{file_path}': {exc}") from exc
    try:
        poller = client.begin_analyze_document(
            LAYOUT_MODEL,
            AnalyzeDocumentRequest(bytes_source=payload),
        )
        return poller.result()
    except ClientAuthenticationError as exc:
        raise AzureExtractionError(f"Azure authentication failed: {exc.message}") from exc
    except HttpResponseError as exc:
        raise AzureExtractionError(f"Azure API error ({exc.status_code}): {exc.message}") from exc
    except ServiceRequestError as exc:
        raise AzureExtractionError(f"Azure network error: {exc}") from exc


def cell_page_number(cell):
    if cell.bounding_regions:
        return cell.bounding_regions[0].page_number
    return None


def table_to_matrix(table):
    matrix = [["" for _ in range(table.column_count)] for _ in range(table.row_count)]
    for cell in table.cells:
        text = normalize_cell(cell.content)
        span = max(1, getattr(cell, "column_span", 1) or 1)
        row = cell.row_index
        col = cell.column_index
        for offset in range(span):
            target = col + offset
            if 0 <= row < table.row_count and 0 <= target < table.column_count:
                matrix[row][target] = text if offset == 0 else matrix[row][target] or text
    return matrix


def dedupe_headers(labels):
    seen = {}
    deduped = []
    for idx, label in enumerate(labels):
        base = label or f"column_{idx + 1}"
        count = seen.get(base, 0)
        seen[base] = count + 1
        deduped.append(base if count == 0 else f"{base}_{count + 1}")
    return deduped


def table_to_dataframe(table):
    matrix = table_to_matrix(table)
    if not matrix:
        return pd.DataFrame()
    header = dedupe_headers(matrix[0])
    body = [row for row in matrix[1:] if any(cell for cell in row)]
    df = pd.DataFrame(body, columns=header) if body else pd.DataFrame(columns=header)
    return cast_numeric_columns(df)


def page_numbers_for_table(table):
    pages = {
        region.page_number
        for cell in table.cells
        for region in (cell.bounding_regions or [])
    }
    return sorted(pages)


def result_to_dataframes(result):
    frames = []
    for table_index, table in enumerate(result.tables or [], start=1):
        df = table_to_dataframe(table)
        if df.empty:
            continue
        pages = page_numbers_for_table(table)
        df.insert(0, "page", pages[0] if pages else None)
        df.insert(1, "table_index", table_index)
        frames.append(df)
    return frames


def extract_tables(file_path, client=None):
    client = client or create_client()
    result = analyze_pdf(client, file_path)
    return result_to_dataframes(result)


def main(file_path, output_dir="extracted_tables_azure"):
    load_env()
    frames = extract_tables(file_path)
    if not frames:
        print("No tables detected by Azure Document Intelligence.")
        return []
    for idx, df in enumerate(frames, start=1):
        print(f"\nTable {idx} (page {df['page'].iloc[0]}):")
        print(df.to_string(index=False))
    written = write_dataframes(frames, output_dir)
    for path in written:
        print(f"Wrote {path}")
    return written


if __name__ == "__main__":
    try:
        main("362ce93b-7ffa-45e1-86f6-77907fbc2bf3.pdf")
    except TableExtractionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
