import csv
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from audit_fulltext_overlap import (tokenize, exact_longest_runs, exhaustive_overlap,
                                    union_semantic_candidates, candidate_inventory_hash, audit)
from finalize_overlap_review import decide_exclusions, finalize


def source(sid, split, evidence, question=None):
    return {'source_id': sid, 'split': split, 'evidence': evidence,
            'question': question or f'Question {sid}', 'response_count': 6,
            'group_id': sid, 'evidence_hash': 'unused'}


def write_csv(path, rows, fieldnames):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)


def test_long_exact_span_detected_without_top_k_retrieval():
    phrase = ' '.join(f'unique{i}' for i in range(50))
    sources = [source('a','train','different lead ' + phrase + ' end'),
               source('b','test','new lead ' + phrase + ' tail'),
               source('c','train','completely different document with no matching detailed instructions')]
    candidates, summary=exhaustive_overlap(sources)
    assert ('a','b') in candidates
    assert candidates[('a','b')]['max_shared_contiguous_words'] >= 50
    assert all(not ('c' in pair) for pair in candidates)
    assert summary['cross_split_source_pairs_examined'] == 2


def test_can_detect_shorter_high_containment_evidence():
    phrase = ' '.join(f'specific{i}' for i in range(32))
    sources = [source('a','train',' '.join(f'intro{i}' for i in range(18)) + ' ' + phrase),
               source('b','val',phrase + ' ' + ' '.join(f'added{i}' for i in range(7)))]
    candidates,_=exhaustive_overlap(sources)
    assert ('a','b') in candidates
    assert candidates[('a','b')]['max_shared_contiguous_words'] == 32
    assert 'high_lexical_overlap' in candidates[('a','b')]['reason']


def test_unrelated_topics_not_forced_to_be_leakage():
    a = 'pour batter onto a skillet and wait for bubbles to appear'
    b = 'roll breadcrumbs gently and heat the oven at a medium temperature'
    pairs,report = exhaustive_overlap([source('a','train',a), source('b','test',b)])
    assert pairs == {}
    assert report['cross_split_source_pairs_examined'] == 1


def test_23_word_exact_overlap_not_claimed_40():
    words=' '.join('word'+str(i) for i in range(23))
    pairs,_=exhaustive_overlap([source('a','train','begin '+words),source('b','test',words+' end')])
    assert ('a','b') in pairs  # Short shared evidence is still worth review.
    assert pairs[('a','b')]['max_shared_contiguous_words'] == 0  # <24-word seed
    assert 'high_passage_overlap' in pairs[('a','b')]['reason']


def test_semantic_candidates_are_retained(tmp_path):
    semantic = tmp_path/'semantic.csv'
    rows=[{'source_id_a':'2','split_a':'test','source_id_b':'1','split_b':'train','similarity':'0.997',
           'evidence_excerpt_a':'first','evidence_excerpt_b':'second'}]
    write_csv(semantic,rows,rows[0].keys())
    candidates={}
    num=union_semantic_candidates(candidates,semantic,[source('1','train','abc'),source('2','test','def')])
    assert num==1
    assert candidates[('1','2')]['reason']=='embedding_candidate_only'
    assert candidates[('1','2')]['embedding_similarity']=='0.997'


def test_source_drop_priority_preserves_training_if_val_already_removed():
    splits={'trA':'train','trB':'train','vaA':'val','vaB':'val','teA':'test'}
    rows=[]
    for a,b in [('trA','vaA'),('vaA','teA'),('trB','teA')]:
        rows.append({'source_id_a':a,'source_id_b':b,'split_a':splits[a],
                     'split_b':splits[b],'review_decision':'shared_evidence'})
    drop,summary=decide_exclusions(splits, rows,candidate_hash=candidate_inventory_hash(rows))
    assert set(drop)=={'vaA','trB'}
    assert summary['verified_edges']==3
    assert 'teA' not in drop


def test_review_must_be_complete():
    splits={'a':'train','b':'test'}
    rows=[{'source_id_a':'a','source_id_b':'b','split_a':'train','split_b':'test','review_decision':''}]
    with pytest.raises(ValueError, match='Unreviewed'):
        decide_exclusions(splits,rows,candidate_hash=candidate_inventory_hash(rows))


def test_reviews_cannot_drop_or_change_candidates():
    splits={'a':'train','b':'test'}
    r={'source_id_a':'a','source_id_b':'b','split_a':'train','split_b':'test',
       'review_decision':'related_only','question_a':'What is a?'}
    digest=candidate_inventory_hash([r])
    r['question_a']='Changed question'
    with pytest.raises(ValueError,match='inventory altered'):
        decide_exclusions(splits,[r],candidate_hash=digest)


def test_related_only_does_not_exclude():
    splits={'a':'train','b':'test','c':'val'}
    row={'source_id_a':'a','source_id_b':'b','split_a':'train','split_b':'test',
         'review_decision':'related_only'}
    drop,summary=decide_exclusions(splits,[row],candidate_hash=candidate_inventory_hash([row]))
    assert not drop
    assert summary['verified_edges']==0


def test_full_integration_manifest_is_non_destructive(tmp_path):
    from check_semantic_leakage import source_hash
    phrase=' '.join('word'+str(i) for i in range(45))
    srcs=[source('1','train','prefix '+phrase), source('2','val', 'start '+phrase),
          source('3','test', 'independent source with unique facts'),
          source('4','train', 'other distinct evidence unrelated to the above')]
    raw=tmp_path/'source_info.jsonl'
    with raw.open('w',encoding='utf-8') as f:
        for s in srcs:
            f.write(json.dumps({'source_id':s['source_id'],'task_type':'QA','source_info':
                                {'question':s['question'],'passages':s['evidence']}})+'\n')
    manifest=tmp_path/'qa_split_manifest.csv'
    manifests=[]
    for s in srcs:
        for x in range(6):
            manifests.append({'source_id':s['source_id'],'group_id':s['source_id'],
                              'split':s['split'],'evidence_hash':source_hash(s['evidence']),
                              'id':s['source_id']+'-'+str(x),'label':'SUPPORTED'})
    write_csv(manifest, manifests, manifests[0].keys())
    integrity=tmp_path/'audit_report.json'
    integrity.write_text(json.dumps({'automated_checks_passed':True}),encoding='utf-8')
    output=tmp_path/'output'
    # Use an empty existing semantic file; no downloading or embedding model needed.
    sem=tmp_path/'semantic.csv'
    write_csv(sem,[],['source_id_a','split_a','source_id_b','split_b','similarity'])
    args=SimpleNamespace(raw=str(raw),manifest=str(manifest),report=str(integrity),
                         semantic_csv=str(sem),output_dir=output,seed=24,min_long_run=40,
                         min_jaccard=0.35,min_containment=0.65,min_shared_ngrams=20)
    original=manifest.read_bytes()
    candidates,report=audit(args)
    assert len(candidates)>=1
    assert manifest.read_bytes()==original
    candidate_csv=output/'fulltext_overlap_candidates.csv'
    reviewed=[]
    with candidate_csv.open(encoding='utf-8-sig',newline='') as f:
        reviewed=list(csv.DictReader(f))
    for r in reviewed:
        r['review_decision']='shared_evidence'
    write_csv(candidate_csv,reviewed,reviewed[0].keys())
    filtered=finalize(raw=raw,manifest=manifest,candidates_csv=candidate_csv,
                      candidates_summary=output/'fulltext_overlap_summary.json',out_dir=output)
    assert filtered['test_unchanged']
    assert filtered['responses_excluded']==6
    assert manifest.read_bytes()==original
    clean_rows=list(csv.DictReader((output/'qa_split_manifest_overlap_filtered.csv').open(encoding='utf-8-sig')))
    assert not any(r['source_id']=='1' for r in clean_rows)
    assert all(r['source_id']!='1' or r['split']!='test' for r in clean_rows)


def test_short_repeated_passage_is_detected_even_if_full_source_differs():
    repeated = ' '.join('meaningful'+str(i) for i in range(17))
    a = 'passage 1:' + repeated + '\npassage 2:' + ' '.join('aonly'+str(i) for i in range(110))
    b = 'passage 1:' + ' '.join('bonly'+str(i) for i in range(110)) + '\npassage 2:' + repeated
    pairs,_=exhaustive_overlap([source('a','train',a), source('b','test',b)])
    assert ('a','b') in pairs
    assert pairs[('a','b')]['best_passage_containment']==1
    assert 'high_passage_overlap' in pairs[('a','b')]['reason']


def test_tokenization_is_case_and_punctuation_normalized():
    assert tokenize('Cost: 250°F!') == tokenize('cost 250 f')


def test_semantic_candidate_with_invalid_split_rejected(tmp_path):
    semantic=tmp_path/'semantic.csv'
    rows=[{'source_id_a':'2','split_a':'train','source_id_b':'1',
           'split_b':'train','similarity':'0.91'}]
    write_csv(semantic,rows,rows[0].keys())
    with pytest.raises(ValueError,match='split changed'):
        union_semantic_candidates({},semantic,[source('1','train','aa'),source('2','test','bb')])
