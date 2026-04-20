import json
import re
import statistics
import sys
from pathlib import Path

import pandas as pd
import pdfplumber


class TableExtractionError(Exception):
    """Raised when the pdfplumber pipeline cannot extract tables from a PDF."""


DEFAULT_CONFIG = {
    "row_y_tolerance": 2.0,
    "max_row_gap": 15.0,
    "column_match_tolerance": 12.0,
    "min_columns": 3,
    "min_data_rows": 1,
    "page_horizontal_padding": 6.0,
    "column_padding": 4.0,
}


def adaptive_config(page, base=None):
    base = dict(base or DEFAULT_CONFIG)
    words = page_words(page)
    if not words:
        return base
    heights = [w["bottom"] - w["top"] for w in words]
    widths = [w["x1"] - w["x0"] for w in words]
    median_height = statistics.median(heights)
    median_width = statistics.median(widths)
    unique_tops = sorted({round(w["top"], 1) for w in words})
    line_gaps = [b - a for a, b in zip(unique_tops, unique_tops[1:]) if b - a > median_height * 0.3]
    median_line_gap = statistics.median(line_gaps) if line_gaps else median_height * 1.2
    row_tolerance = max(1.0, median_height * 0.3)
    rows = group_words_into_rows(words, row_tolerance)
    word_gaps = [
        b["x0"] - a["x1"]
        for row in rows
        for a, b in zip(row, row[1:])
        if b["x0"] - a["x1"] > 0
    ]
    median_word_gap = statistics.median(word_gaps) if word_gaps else median_width * 0.5
    base.update(
        {
            "row_y_tolerance": row_tolerance,
            "max_row_gap": max(median_line_gap * 1.8, median_height * 1.5),
            "column_match_tolerance": max(median_width, median_height),
            "page_horizontal_padding": max(3.0, median_width * 0.5),
            "column_padding": max(1.5, median_word_gap * 0.5),
        }
    )
    return base


def page_words(page):
    return page.extract_words(keep_blank_chars=False, use_text_flow=True)


def group_words_into_rows(words, y_tolerance):
    sorted_words = sorted(words, key=lambda w: (w["top"], w["x0"]))
    rows = []
    current = []
    current_top = None
    for word in sorted_words:
        if current_top is None or abs(word["top"] - current_top) <= y_tolerance:
            current.append(word)
            if current_top is None:
                current_top = word["top"]
        else:
            rows.append(sorted(current, key=lambda w: w["x0"]))
            current = [word]
            current_top = word["top"]
    if current:
        rows.append(sorted(current, key=lambda w: w["x0"]))
    return rows


def compress_row_into_columns(row, tolerance):
    if not row:
        return []
    columns = [[row[0]]]
    for word in row[1:]:
        last_group = columns[-1]
        last_word = last_group[-1]
        if word["x0"] - last_word["x1"] <= tolerance:
            last_group.append(word)
        else:
            columns.append([word])
    merged = []
    for group in columns:
        x0 = min(w["x0"] for w in group)
        x1 = max(w["x1"] for w in group)
        top = min(w["top"] for w in group)
        bottom = max(w["bottom"] for w in group)
        text = " ".join(w["text"] for w in group)
        merged.append({"x0": x0, "x1": x1, "top": top, "bottom": bottom, "text": text})
    return merged


def column_centers(row):
    return [(w["x0"] + w["x1"]) / 2 for w in row]


def row_matches_header(row, header_centers, tolerance, min_columns):
    centers = column_centers(row)
    aligned = sum(1 for c in centers if any(abs(c - hc) <= tolerance for hc in header_centers))
    return aligned >= min_columns


def detect_tables_on_page(page, config):
    words = page_words(page)
    rows = group_words_into_rows(words, config["row_y_tolerance"])
    merged_rows = [compress_row_into_columns(r, config["column_padding"] * 2) for r in rows]
    tables = []
    i = 0
    while i < len(merged_rows):
        header = merged_rows[i]
        if len(header) < config["min_columns"]:
            i += 1
            continue
        header_centers = column_centers(header)
        matched = []
        j = i + 1
        prev_bottom = max(w["bottom"] for w in header)
        while j < len(merged_rows):
            candidate = merged_rows[j]
            if not candidate:
                j += 1
                continue
            candidate_top = min(w["top"] for w in candidate)
            if candidate_top - prev_bottom > config["max_row_gap"]:
                break
            if row_matches_header(candidate, header_centers, config["column_match_tolerance"], config["min_columns"]):
                matched.append(candidate)
                prev_bottom = max(w["bottom"] for w in candidate)
            else:
                break
            j += 1
        if len(matched) >= config["min_data_rows"]:
            tables.append({"header": header, "data": matched})
            i = j
        else:
            i += 1
    return tables


def boundary_from_data(data_words, left_x, right_x, fallback):
    overlapping = [w for w in data_words if w["x1"] > left_x and w["x0"] < right_x]
    if not overlapping:
        return fallback
    overlapping.sort(key=lambda w: w["x0"])
    best_gap = 0.0
    best_mid = fallback
    prev_right = left_x
    for word in overlapping:
        gap = word["x0"] - prev_right
        if gap > best_gap:
            best_gap = gap
            best_mid = (prev_right + word["x0"]) / 2
        prev_right = max(prev_right, word["x1"])
    final_gap = right_x - prev_right
    if final_gap > best_gap:
        best_mid = (prev_right + right_x) / 2
    return best_mid


def compute_boundaries(header, data_rows, config, page_width):
    data_words = [w for row in data_rows for w in row]
    padding = config["column_padding"]
    page_pad = config["page_horizontal_padding"]
    left = max(0.0, min(w["x0"] for w in header + data_words) - page_pad)
    right = min(page_width, max(w["x1"] for w in header + data_words) + page_pad)
    boundaries = [left - padding]
    for current, nxt in zip(header, header[1:]):
        midpoint = (current["x1"] + nxt["x0"]) / 2
        boundaries.append(boundary_from_data(data_words, current["x1"], nxt["x0"], midpoint))
    boundaries.append(right + padding)
    return boundaries


def assign_to_columns(row_words, boundaries):
    cells = [[] for _ in range(len(boundaries) - 1)]
    for word in row_words:
        center = (word["x0"] + word["x1"]) / 2
        for idx in range(len(boundaries) - 1):
            if boundaries[idx] <= center < boundaries[idx + 1]:
                cells[idx].append(word["text"])
                break
    return [" ".join(c) for c in cells]


def normalize_cell(value):
    if value is None:
        return ""
    return re.sub(r"\s+", " ", value).strip()


def to_number(value):
    if value is None or value == "":
        return None
    try:
        return float(str(value).replace(".", "").replace(",", "."))
    except (AttributeError, ValueError):
        return None


def is_numeric_column(values):
    non_empty = [v for v in values if v not in (None, "")]
    if not non_empty:
        return False
    parsed = [to_number(v) for v in non_empty]
    return sum(1 for p in parsed if p is not None) / len(non_empty) >= 0.6


def cast_numeric_columns(df):
    for column in df.columns:
        if is_numeric_column(df[column].tolist()):
            df[column] = df[column].map(to_number)
    return df


def build_dataframe(table, config, page_width):
    header = table["header"]
    data_rows = table["data"]
    boundaries = compute_boundaries(header, data_rows, config, page_width)
    labels = [normalize_cell(cell["text"]) for cell in header]
    rows = [assign_to_columns(row, boundaries) for row in data_rows]
    cleaned = [[normalize_cell(c) for c in row] for row in rows]
    cleaned = [row for row in cleaned if any(row)]
    if not cleaned:
        return pd.DataFrame(columns=labels)
    df = pd.DataFrame(cleaned, columns=labels)
    return cast_numeric_columns(df)


def format_config_comparison(default, adaptive):
    keys = sorted(set(default) | set(adaptive))
    header = f"{'parameter':<28}{'default':>12}{'adaptive':>12}{'delta':>14}"
    lines = [header, "-" * len(header)]
    for key in keys:
        d = default.get(key)
        a = adaptive.get(key)
        if isinstance(d, (int, float)) and isinstance(a, (int, float)) and d:
            delta_str = f"{(a - d) / d * 100:+.1f}%"
        elif d == a:
            delta_str = "="
        else:
            delta_str = "-"
        d_str = f"{d:.3f}" if isinstance(d, float) else str(d)
        a_str = f"{a:.3f}" if isinstance(a, float) else str(a)
        lines.append(f"{key:<28}{d_str:>12}{a_str:>12}{delta_str:>14}")
    return "\n".join(lines)


def log_adaptive_config(page_number, default, adaptive):
    print(f"\n[adaptive config] page {page_number}")
    print(format_config_comparison(default, adaptive))


def extract_pdf_as_dataframes(file_path, config=None, adaptive=False):
    base_config = config or DEFAULT_CONFIG
    frames = []
    try:
        pdf_context = pdfplumber.open(file_path)
    except FileNotFoundError as exc:
        raise TableExtractionError(f"PDF not found: {file_path}") from exc
    except Exception as exc:
        raise TableExtractionError(f"Failed to open PDF '{file_path}': {exc}") from exc
    with pdf_context as pdf:
        if not pdf.pages:
            raise TableExtractionError("The provided PDF contains no pages.")
        for page_number, page in enumerate(pdf.pages, start=1):
            try:
                page_config = adaptive_config(page, base=base_config) if adaptive else base_config
                if adaptive:
                    log_adaptive_config(page_number, base_config, page_config)
                for table_index, table in enumerate(detect_tables_on_page(page, page_config), start=1):
                    df = build_dataframe(table, page_config, page.width)
                    if df.empty:
                        continue
                    df.insert(0, "page", page_number)
                    df.insert(1, "table_index", table_index)
                    frames.append(df)
            except Exception as exc:
                print(f"[warn] pdfplumber: skipping page {page_number} ({exc})", file=sys.stderr)
    return frames


def write_dataframes(frames, output_dir):
    output_path = Path(output_dir)
    try:
        output_path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise TableExtractionError(f"Cannot create output directory '{output_path}': {exc}") from exc
    written = []
    for idx, df in enumerate(frames, start=1):
        csv_target = output_path / f"table_{idx:02d}.csv"
        json_target = output_path / f"table_{idx:02d}.json"
        try:
            df.to_csv(csv_target, index=False)
            df.to_json(json_target, orient="records", force_ascii=False, indent=2)
        except OSError as exc:
            raise TableExtractionError(f"Failed to write '{csv_target}' or '{json_target}': {exc}") from exc
        written.extend([csv_target, json_target])
    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined_target = output_path / "all_tables.csv"
        try:
            combined.to_csv(combined_target, index=False)
        except OSError as exc:
            raise TableExtractionError(f"Failed to write '{combined_target}': {exc}") from exc
        written.append(combined_target)
    return written


def main(file_path, output_dir="extracted_tables", config=None, adaptive=False):
    frames = extract_pdf_as_dataframes(file_path, config=config, adaptive=adaptive)
    if not frames:
        print("No tabular data detected.")
        return []
    for idx, df in enumerate(frames, start=1):
        print(f"\nTable {idx}:")
        print(df.to_string(index=False))
    written = write_dataframes(frames, output_dir)
    for path in written:
        print(f"Wrote {path}")
    return written


if __name__ == "__main__":
    try:
        main("362ce93b-7ffa-45e1-86f6-77907fbc2bf3.pdf", adaptive=True)
    except TableExtractionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
