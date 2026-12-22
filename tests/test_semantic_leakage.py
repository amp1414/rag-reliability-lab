"""Offline tests: source validation and cross-split similarity candidate generation."""
from pathlib import Path
import csv
import importlib.util
import json
import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'check_semantic_leakage.py'
spec = importlib.util.spec_from_file_location('check_semantic_leakage', SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def write_input(tmp_path, contradictory=False):
    raw = tmp_path / 'source_info.jsonl'
    mf = tmp_path / 'qa_split_manifest.csv'
    records = []
    rows = []
    for sid, split, evidence in [('10', 'train', 'Apple refund policy 14 days'), ('20', 'val', 'Banana refund policy 30 days'), ('30', 'test', 'Orange policy 60 days')]:
        records.append({'source_id': int(sid), 'task_type': 'QA', 'source_info': {'question': f'What is {sid}?', 'passages': evidence}})
        for r in range(6):
            rows.append({'source_id': sid, 'group_id': sid, 'split': split if not (contradictory and sid == '10' and r == 3) else 'test', 'evidence_hash': mod.source_hash(evidence)})
    raw.write_text('\n'.join(json.dumps(x) for x in records) + '\n', encoding='utf8')
    with mf.open('w', encoding='utf8', newline='') as f:
        w=csv.DictWriter(f, fieldnames=['source_id', 'group_id', 'split', 'evidence_hash'])
        w.writeheader();w.writerows(rows)
    return raw, mf


def test_load_sources_validates_manifest_and_original(tmp_path):
    raw, mf=write_input(tmp_path)
    records=mod.load_sources(raw, mf)
    assert len(records) == 3
    assert {r['response_count'] for r in records} == {6}


def test_manifest_split_inconsistency_fails(tmp_path):
    raw, mf=write_input(tmp_path, contradictory=True)
    with pytest.raises(ValueError, match='inconsistent split'):
        mod.load_sources(raw, mf)


def test_evidence_hash_mismatch_fails(tmp_path):
    raw, mf=write_input(tmp_path)
    raw.write_text(raw.read_text().replace('Banana refund policy 30 days', 'Banana refund policy 31 days'))
    with pytest.raises(ValueError, match='changed since manifest'):
        mod.load_sources(raw, mf)


def test_chunk_overlap_covers_last_word():
    text=' '.join(str(i) for i in range(251))
    parts=mod.word_chunks(text, max_words=100, overlap_words=20)
    assert parts[-1].split()[-1]=='250'
    assert parts[0].split()[-1] == '99'
    assert parts[1].split()[0] == '80'


def test_similarity_excludes_same_split_and_ranks_pairs():
    sources=[{'source_id': 'a', 'split': 'train', 'question': 'A'},
             {'source_id': 'b', 'split': 'train', 'question': 'B'},
             {'source_id': 'c', 'split': 'test', 'question': 'C'}]
    chunks=['aa', 'bb', 'cc']
    vectors=np.array([[1.0,0.0], [0.99,0.01], [1.0,0.0]])
    pairs=mod.top_cross_split_pairs(vectors,[0,1,2],sources,top_k_per_chunk=2,block_size=2)
    assert pairs[0][0] > 0.999
    assert {(min(a,b),max(a,b)) for _,a,b,*_ in pairs} == {(0,2),(1,2)}
    results=mod.build_review_rows(pairs,sources,chunks,threshold=0.85,max_pairs=10)
    assert all(x['split_a']!=x['split_b'] for x in results)
    assert results[0]['above_review_threshold']
