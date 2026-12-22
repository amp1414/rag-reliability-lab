"""Create a local-only HTML spot-check report for RAGTruth source-overlap review.

Run from the RAG Reliability Lab project root:
  python scripts/inspect_overlap_decisions.py

Uses standard Python only. Does not modify datasets or review decisions.
"""
from __future__ import annotations
import argparse
import csv
import html
import json
from pathlib import Path

# Embedding-only pairs whose question wording is especially similar.
FOCUS = {
    frozenset(('14439', '15401')),
    frozenset(('14309', '15112')),
    frozenset(('14352', '15121')),
    frozenset(('14325', '15459')),
    frozenset(('12404', '14465')),
    frozenset(('14465', '15255')),
    frozenset(('15109', '15203')),
    frozenset(('14309', '15419')),
}


def build(raw_path: Path, review_csv: Path, output: Path) -> int:
    with review_csv.open(encoding='utf-8-sig', newline='') as f:
        candidates = list(csv.DictReader(f))
    selected = [r for r in candidates if r.get('review_decision') == 'shared_evidence'
                or frozenset((r['source_id_a'], r['source_id_b'])) in FOCUS]
    if not selected:
        raise ValueError('No flagged pairs found to inspect')
    ids = {r[k] for r in selected for k in ('source_id_a', 'source_id_b')}
    sources = {}
    with raw_path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            sid = str(obj.get('source_id', ''))
            if sid not in ids:
                continue
            info = obj.get('source_info') or {}
            sources[sid] = {'question': str(info.get('question', '')),
                            'evidence': str(info.get('passages', ''))}
    missing = ids - set(sources)
    if missing:
        raise ValueError('Missing original sources: ' + ', '.join(sorted(missing)))
    h = ["<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>",
         '<title>RAGTruth evidence overlap spot-check</title>',
         '<style>body{font-family:system-ui,Arial,sans-serif;max-width:1250px;margin:2rem auto;padding:0 1rem;color:#202833;line-height:1.45}h1{margin-bottom:.3rem}p.note{color:#58616e}section{border-top:2px solid #e0e5eb;margin:2.5rem 0;padding-top:1rem}div.pair{display:grid;grid-template-columns:1fr 1fr;gap:1rem}article{padding:1rem;background:#f5f6f8;border:1px solid #d8dee5;border-radius:.5rem;min-width:0}pre{white-space:pre-wrap;word-break:break-word;font:13px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace}span.label{padding:.15rem .45rem;border-radius:.3rem;background:#e0e5eb;font-size:.8rem}@media(max-width:750px){div.pair{grid-template-columns:1fr}}</style>',
         '</head><body><h1>RAGTruth — Full-source overlap spot-check</h1>',
         '<p class="note">Read-only report of flagged or potentially ambiguous pairs. The reviewed CSV is a proposal; inspect complete source passages before adopting exclusions. This report intentionally remains local.</p>']
    esc = html.escape
    for idx, row in enumerate(selected, 1):
        h.append(f"<section><h2>#{idx} — {esc(row['source_id_a'])} vs {esc(row['source_id_b'])} <span class='label'>{esc(row['review_decision'])}</span></h2>")
        h.append(f"<p><b>Reason:</b> {esc(row.get('reason',''))}<br><b>Review notes:</b> {esc(row.get('review_notes',''))}</p><div class='pair'>")
        for side in ('a', 'b'):
            sid = row['source_id_'+side]
            src = sources[sid]
            h.append(f"<article><b>Source {esc(sid)} ({esc(row['split_'+side])})</b>"
                     f"<p><b>Question:</b> {esc(src['question'])}</p><pre>{esc(src['evidence'])}</pre></article>")
        h.append('</div></section>')
    h.append('</body></html>')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text('\n'.join(h), encoding='utf-8')
    return len(selected)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--raw', type=Path, default=Path('data/raw/ragtruth/source_info.jsonl'))
    p.add_argument('--review-csv', type=Path, default=Path('results/milestone_a/fulltext_overlap_review_proposed.csv'))
    p.add_argument('--output', type=Path, default=Path('results/milestone_a/overlap_spotcheck.html'))
    args = p.parse_args()
    n = build(args.raw, args.review_csv, args.output)
    print(f'Saved {n} source comparisons to {args.output}; original data unchanged.')


if __name__ == '__main__':
    main()
