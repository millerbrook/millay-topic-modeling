"""Topic modeling for parsed poem files using BERTopic.

Steps:
 1. Load poem files produced by parse_millay_poems.py (pattern: <BOOKABBR>__Title.txt)
 2. Build a DataFrame with columns: id, filename, book_abbr, title, text, line_count, char_count
 3. Optional preprocessing (lowercase, strip duplicates, remove very short docs)
 4. Create embeddings via SentenceTransformer
 5. Fit BERTopic with configurable parameters
 6. Save: topic_info.csv, doc_topics.csv, model (if requested), HTML visualizations

Usage:
  python topic_model_poems.py --poems-dir millay_poems --out-dir topic_output \
      --min-lines 3 --embedding-model all-mpnet-base-v2 --save-model

Requires: pip install -r requirements.txt
"""
from __future__ import annotations
import os
import re
import argparse
import json
from dataclasses import dataclass
from typing import List, Optional

import pandas as pd
from tqdm import tqdm

# Lazy imports for heavy libs
# (So user can run --inspect before installing everything, if desired)

@dataclass
class PoemDoc:
    pid: int
    filename: str
    book_abbr: str
    title: str
    text: str
    line_count: int
    char_count: int


def extract_book_abbr(filename: str) -> str:
    base = os.path.basename(filename)
    m = re.match(r'^([A-Z0-9]{2,})__', base)
    return m.group(1) if m else 'UNK'


def load_poems(poems_dir: str, min_lines: int = 1, lowercase: bool = False) -> List[PoemDoc]:
    poems: List[PoemDoc] = []
    files = [f for f in os.listdir(poems_dir) if f.lower().endswith('.txt')]
    pid = 0
    for fname in sorted(files):
        path = os.path.join(poems_dir, fname)
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read().strip('\n')
        lines = content.splitlines()
        if not lines:
            continue
        title = lines[0].strip()
        body_lines = lines[1:]
        # remove empty leading lines in body
        while body_lines and not body_lines[0].strip():
            body_lines.pop(0)
        if len(body_lines) + 1 < min_lines:
            continue
        full_text = title + '\n' + '\n'.join(body_lines)
        if lowercase:
            full_text = full_text.lower()
            title = title.lower()
        poems.append(PoemDoc(
            pid=pid,
            filename=fname,
            book_abbr=extract_book_abbr(fname),
            title=title,
            text=full_text,
            line_count=len(lines),
            char_count=len(full_text)
        ))
        pid += 1
    return poems


def build_dataframe(poems: List[PoemDoc]) -> pd.DataFrame:
    data = [{
        'pid': p.pid,
        'filename': p.filename,
        'book_abbr': p.book_abbr,
        'title': p.title,
        'text': p.text,
        'line_count': p.line_count,
        'char_count': p.char_count
    } for p in poems]
    return pd.DataFrame(data)


def run_bertopic(df: pd.DataFrame, args):
    from bertopic import BERTopic
    from sentence_transformers import SentenceTransformer
    import umap
    import hdbscan

    docs = df['text'].tolist()

    print(f"Embedding {len(docs)} documents with model: {args.embedding_model}")
    embed_model = SentenceTransformer(args.embedding_model)

    # Dimensionality reduction
    umap_model = umap.UMAP(
        n_neighbors=args.umap_neighbors,
        n_components=args.umap_components,
        min_dist=args.umap_min_dist,
        metric='cosine',
        random_state=args.random_state,
    )

    # Clustering model
    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        metric='euclidean',
        cluster_selection_method='eom',
        prediction_data=True
    )

    topic_model = BERTopic(
        embedding_model=embed_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        top_n_words=args.top_n_words,
        n_gram_range=(1, args.max_ngram),
        verbose=True,
        calculate_probabilities=True,
        nr_topics=None  # initial, can reduce later
    )

    topics, probs = topic_model.fit_transform(docs)

    df['topic'] = topics
    if probs is not None:
        df['topic_prob'] = [max(p) if p is not None and len(p) else None for p in probs]

    return topic_model, df


def save_outputs(topic_model, df: pd.DataFrame, out_dir: str, save_model: bool):
    os.makedirs(out_dir, exist_ok=True)

    # Topic info
    info = topic_model.get_topic_info()
    info.to_csv(os.path.join(out_dir, 'topic_info.csv'), index=False)

    # Document-topic assignments
    df[['pid','filename','book_abbr','title','topic','topic_prob']].to_csv(
        os.path.join(out_dir, 'doc_topics.csv'), index=False
    )

    # JSON summary
    summary = {
        'n_documents': len(df),
        'n_topics_incl_outliers': info.shape[0],
        'unique_topics_excl_outlier': int((info['Topic']>=0).sum()),
        'topics': info.to_dict(orient='records')
    }
    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # Visualizations (optional heavy) - wrap in try to avoid failing entire run
    try:
        fig_path = os.path.join(out_dir, 'topics_visualization.html')
        topic_model.visualize_topics().write_html(fig_path)
    except Exception as e:
        print(f"Visualization (topics) failed: {e}")
    try:
        topic_model.visualize_barchart(top_n_topics=20).write_html(os.path.join(out_dir, 'topics_barchart.html'))
    except Exception as e:
        print(f"Visualization (barchart) failed: {e}")
    try:
        topic_model.visualize_hierarchy().write_html(os.path.join(out_dir, 'topics_hierarchy.html'))
    except Exception as e:
        print(f"Visualization (hierarchy) failed: {e}")

    if save_model:
        try:
            topic_model.save(os.path.join(out_dir, 'bertopic_model'))
        except Exception as e:
            print(f"Could not save model: {e}")


def main():
    parser = argparse.ArgumentParser(description="Topic modeling for poem corpus using BERTopic")
    parser.add_argument('--poems-dir', default='millay_poems', help='Directory with poem .txt files')
    parser.add_argument('--out-dir', default='topic_output', help='Output directory')
    parser.add_argument('--min-lines', type=int, default=3, help='Minimum total lines (title+body) to include a poem')
    parser.add_argument('--lowercase', action='store_true', help='Lowercase all text before modeling')
    parser.add_argument('--embedding-model', default='all-mpnet-base-v2', help='SentenceTransformer model name')
    parser.add_argument('--umap-neighbors', type=int, default=12)
    parser.add_argument('--umap-components', type=int, default=8)
    parser.add_argument('--umap-min-dist', type=float, default=0.05)
    parser.add_argument('--min-cluster-size', type=int, default=6)
    parser.add_argument('--min-samples', type=int, default=1)
    parser.add_argument('--top-n-words', type=int, default=10)
    parser.add_argument('--max-ngram', type=int, default=2, help='Upper bound for n-gram range (1..max)')
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument('--save-model', action='store_true', help='Persist trained BERTopic model')
    parser.add_argument('--inspect-only', action='store_true', help='List docs and exit')
    args = parser.parse_args()

    if not os.path.isdir(args.poems_dir):
        raise SystemExit(f"Poems directory not found: {args.poems_dir}")

    poems = load_poems(args.poems_dir, min_lines=args.min_lines, lowercase=args.lowercase)
    if not poems:
        raise SystemExit("No poems loaded. Check directory or lower --min-lines.")

    df = build_dataframe(poems)

    if args.inspect_only:
        print(df.head())
        print(f"Total docs: {len(df)}")
        return

    topic_model, df_with_topics = run_bertopic(df, args)
    save_outputs(topic_model, df_with_topics, args.out_dir, save_model=args.save_model)
    print(f"Done. Outputs in {args.out_dir}")

if __name__ == '__main__':
    main()
