"""Parse poetry from multiple Project Gutenberg books into individual poem files.

Features:
  * Downloads specified Gutenberg .txt files (unless --skip-download)
  * Strips Gutenberg header/footer license text
  * Extracts book title (from metadata 'Title:' line or heuristic) and builds an abbreviation
  * Applies poem segmentation rules:
        - Blank line boundaries, ignoring standalone number lines
        - Ignore ALL-CAPS section headings (SECTION TWO, etc.)
        - Detect multipart parent sequences (configured or heuristic Roman numeral subsections)
        - Skip pure numeric lines and Gutenberg artifacts
  * Outputs each poem as: <BOOKABBR>__<Sanitized_Poem_Title>.txt
  * Handles duplicate poem titles within a book by suffixing _2, _3, etc.
  * Generates consolidated JSON/CSV reports including book metadata
  * Optional config file for multipart parents & custom book abbreviations
"""

import os
import re
import json
import csv
import argparse
from collections import defaultdict
from typing import List, Dict, Optional

try:
    import requests
except ImportError:
    requests = None

GUTENBERG_URLS = [
    "https://www.gutenberg.org/cache/epub/4399/pg4399.txt",
    "https://www.gutenberg.org/cache/epub/59474/pg59474.txt",
    "https://www.gutenberg.org/cache/epub/1247/pg1247.txt",
    "https://www.gutenberg.org/cache/epub/109/pg109.txt",
    "https://www.gutenberg.org/cache/epub/59167/pg59167.txt",
]

OUTPUT_DIR_DEFAULT = 'millay_poems'
CONFIG_FILE = 'poem_parser_config.json'
REPORT_JSON = 'poem_report.json'
REPORT_CSV = 'poem_report.csv'

# Patterns
NUMBER_LINE_RE = re.compile(r'^\s*\d+\s*$')
ALL_CAPS_SECTION_RE = re.compile(r'^[A-Z0-9 ,;&:\'"\-]{3,}$')
SIMPLE_ROMAN_RE = re.compile(r'^(?:[IVX]{1,4})$')

def load_config():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"Warning: failed to read config file {CONFIG_FILE}: {e}")
    return {"multipart_parents": [], "roman_numeral_max_length": 4, "book_abbreviations": {}}

def sanitize_title(title: str) -> str:
    base = re.sub(r"[\"'’!?,.;:()—-]", "", title)
    base = re.sub(r"\s+", " ", base).strip()
    base = base.replace(' ', '_')
    return base

def is_all_caps_section(line: str) -> bool:
    txt = line.strip()
    if len(txt) == 0:
        return False
    if ALL_CAPS_SECTION_RE.match(txt) and any(c.isalpha() for c in txt):
        letters = [c for c in txt if c.isalpha()]
        if letters and sum(1 for c in letters if c.isupper()) / len(letters) > 0.8:
            return True
    return False

def detect_multipart_parent(line: str, config_parent_titles):
    stripped = line.strip()
    if stripped in config_parent_titles:
        return stripped
    return None

def parse_lines(lines: List[str], config, book_title: str):
    poems = []
    current_title: Optional[str] = None
    current_lines: List[str] = []
    in_multipart_parent = False
    multipart_parent_title: Optional[str] = None
    config_parents = set(config.get('multipart_parents', []))

    i = 0
    n = len(lines)

    def flush_poem():
        nonlocal current_title, current_lines
        if current_title and current_lines:
            while current_lines and not current_lines[-1].strip():
                current_lines.pop()
            poems.append({'title': current_title.strip(), 'lines': current_lines[:]})
        current_title = None
        current_lines = []

    while i < n:
        line = lines[i].rstrip('\n')
        stripped = line.strip()
        if NUMBER_LINE_RE.match(stripped):
            i += 1
            continue
        if is_all_caps_section(stripped):
            i += 1
            continue
        if not current_title and not stripped:
            i += 1
            continue
        if not current_title:
            mp = detect_multipart_parent(stripped, config_parents)
            if mp:
                in_multipart_parent = True
                multipart_parent_title = mp
                i += 1
                continue
            look_ahead_i = i + 1
            found_romans = []
            scanned_non_empty = 0
            while look_ahead_i < n and scanned_non_empty < 12 and len(found_romans) < 3:
                la = lines[look_ahead_i].strip()
                if not la:
                    look_ahead_i += 1
                    continue
                if NUMBER_LINE_RE.match(la) or is_all_caps_section(la):
                    look_ahead_i += 1
                    continue
                scanned_non_empty += 1
                if SIMPLE_ROMAN_RE.match(la):
                    if la not in found_romans:
                        found_romans.append(la)
                else:
                    break
                look_ahead_i += 1
            if len(found_romans) >= 2:
                in_multipart_parent = True
                multipart_parent_title = stripped
                i += 1
                continue
            if in_multipart_parent and SIMPLE_ROMAN_RE.match(stripped):
                current_title = f"{multipart_parent_title} {stripped}"
                current_lines = []
                i += 1
                while i < n:
                    peek = lines[i].strip()
                    if not peek or NUMBER_LINE_RE.match(peek) or is_all_caps_section(peek):
                        i += 1
                        continue
                    break
                continue
            if stripped:
                current_title = stripped
                current_lines = []
                i += 1
                continue
            else:
                i += 1
                continue
        else:
            if not stripped:
                j = i + 1
                while j < n:
                    test = lines[j].strip()
                    if not test:
                        j += 1
                        continue
                    if NUMBER_LINE_RE.match(test) or is_all_caps_section(test):
                        j += 1
                        continue
                    flush_poem()
                    break
                if j >= n:
                    flush_poem()
                    break
                i += 1
                continue
            else:
                if in_multipart_parent and SIMPLE_ROMAN_RE.match(stripped) and stripped in {'I','II','III','IV','V','VI','VII','VIII','IX','X'}:
                    flush_poem()
                    current_title = f"{multipart_parent_title} {stripped}"
                    current_lines = []
                    i += 1
                    while i < n:
                        peek = lines[i].strip()
                        if not peek or NUMBER_LINE_RE.match(peek) or is_all_caps_section(peek):
                            i += 1
                            continue
                        break
                    continue
                current_lines.append(line)
                i += 1
                continue
    flush_poem()
    for p in poems:
        p['book_title'] = book_title
    return poems

def write_poems(poems, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    counts = defaultdict(int)
    for poem in poems:
        raw_title = poem['title']
        book_abbr = poem['book_abbr']
        poem_base = sanitize_title(raw_title)
        counts[(book_abbr, poem_base)] += 1
        if counts[(book_abbr, poem_base)] > 1:
            fname = f"{book_abbr}__{poem_base}_{counts[(book_abbr, poem_base)]}.txt"
        else:
            fname = f"{book_abbr}__{poem_base}.txt"
        path = os.path.join(output_dir, fname)
        with open(path, 'w', encoding='utf-8') as out:
            out.write(raw_title + '\n')
            out.write('\n'.join(poem['lines']).rstrip() + '\n')
        poem['filename'] = fname

def write_report(poems):
    report_entries = []
    for p in poems:
        report_entries.append({
            'title': p['title'],
            'filename': p.get('filename'),
            'line_count': len(p['lines']),
            'book_title': p.get('book_title'),
            'book_abbr': p.get('book_abbr')
        })
    with open(REPORT_JSON, 'w', encoding='utf-8') as jf:
        json.dump(report_entries, jf, ensure_ascii=False, indent=2)
    with open(REPORT_CSV, 'w', encoding='utf-8', newline='') as cf:
        writer = csv.writer(cf)
        writer.writerow(['title', 'filename', 'line_count', 'book_title', 'book_abbr'])
        for e in report_entries:
            writer.writerow([e['title'], e['filename'], e['line_count'], e['book_title'], e['book_abbr']])

HEADER_START_RE = re.compile(r'^\*\*\* *START OF.*$', re.IGNORECASE)
HEADER_END_RE = re.compile(r'^\*\*\* *END OF.*$', re.IGNORECASE)

def strip_gutenberg_wrappers(text: str) -> str:
    lines = text.splitlines()
    start_idx = 0
    end_idx = len(lines)
    for i, ln in enumerate(lines):
        if HEADER_START_RE.match(ln.strip()):
            start_idx = i + 1
            break
    for j in range(len(lines)-1, -1, -1):
        if HEADER_END_RE.match(lines[j].strip()):
            end_idx = j
            break
    core = lines[start_idx:end_idx]
    return '\n'.join(core)

TITLE_META_RE = re.compile(r'^Title:\s*(.+)$', re.IGNORECASE)

def extract_book_title(raw_text: str) -> str:
    for line in raw_text.splitlines():
        m = TITLE_META_RE.match(line.strip())
        if m:
            title = m.group(1).strip()
            title = re.sub(r'\s*\[.*?\]\s*$', '', title).strip()
            if title:
                return title
    lines = raw_text.splitlines()
    for i in range(min(300, len(lines))):
        ln = lines[i].strip()
        if ln and '_by_' in ln.lower():
            return re.sub(r'_+', '', ln)
    return "Unknown Book"

def build_book_abbr(title: str, custom_map: Dict[str, str]) -> str:
    if title in custom_map:
        return custom_map[title]
    words = re.sub(r'[^A-Za-z0-9 ]', ' ', title).split()
    if not words:
        return 'BOOK'
    filtered = [w for w in words if len(w) > 2][:6]
    if not filtered:
        filtered = words[:4]
    abbr = ''.join(w[0] for w in filtered).upper()
    return abbr or 'BOOK'

def download_books(urls: List[str], force: bool=False) -> Dict[str, str]:
    if requests is None:
        raise RuntimeError("The 'requests' library is required to download Gutenberg texts. Install it.")
    texts = {}
    for url in urls:
        filename = os.path.basename(url)
        local = filename
        if force or not os.path.exists(local):
            print(f"Downloading {url} -> {local}")
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            with open(local, 'wb') as f:
                f.write(resp.content)
        else:
            print(f"Using cached file {local}")
        with open(local, 'r', encoding='utf-8', errors='ignore') as f:
            texts[local] = f.read()
    return texts

def segment_book_into_poems(full_text: str, config) -> List[Dict]:
    stripped = strip_gutenberg_wrappers(full_text)
    book_title = extract_book_title(full_text)
    lines = stripped.splitlines()
    poems = parse_lines(lines, config, book_title)
    return poems

def main():
    parser = argparse.ArgumentParser(description="Parse poems from multiple Gutenberg books.")
    parser.add_argument('--output-dir', default=OUTPUT_DIR_DEFAULT, help='Directory for poem output files')
    parser.add_argument('--skip-download', action='store_true', help='Skip downloading if files exist')
    parser.add_argument('--force-download', action='store_true', help='Force re-download of all files')
    parser.add_argument('--limit', type=int, default=None, help='Limit number of books processed')
    args = parser.parse_args()

    config = load_config()
    custom_book_abbr = config.get('book_abbreviations', {})

    urls = GUTENBERG_URLS
    if args.limit is not None:
        urls = urls[:args.limit]

    if args.skip_download and any(not os.path.exists(os.path.basename(u)) for u in urls):
        print("Some files missing locally; remove --skip-download or allow download.")
        return

    texts = download_books(urls, force=args.force_download) if not args.skip_download else {
        os.path.basename(u): open(os.path.basename(u), 'r', encoding='utf-8', errors='ignore').read() for u in urls
    }

    all_poems = []
    for local_name, raw_text in texts.items():
        book_title = extract_book_title(raw_text)
        book_abbr = build_book_abbr(book_title, custom_book_abbr)
        poems = segment_book_into_poems(raw_text, config)
        for p in poems:
            p['book_abbr'] = book_abbr
        print(f"Book '{book_title}' ({book_abbr}) -> {len(poems)} poems")
        all_poems.extend(poems)

    print(f"Total poems parsed: {len(all_poems)}. Writing outputs...")
    write_poems(all_poems, args.output_dir)
    write_report(all_poems)
    print(f"Done. Output dir: {args.output_dir}. Reports: {REPORT_JSON}, {REPORT_CSV}")

if __name__ == '__main__':
    main()
