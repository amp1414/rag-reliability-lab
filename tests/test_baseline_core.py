"""CPU-only regression tests for Milestone B. Never download the model."""
import csv
import json
from pathlib import Path
import sys
import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[1] / 'scripts'
sys.path.insert(0, str(SCRIPT_DIR))
import baseline_core as b
import run_zero_shot_baseline as z


def sample_predictions():
    return [
        {"response_id":"1", "gold_label":"SUPPORTED", "predicted_label":"SUPPORTED", "source_id":"a", "generator":"g1", "latency_seconds":1},
        {"response_id":"2", "gold_label":"SUPPORTED", "predicted_label":"UNSUPPORTED", "source_id":"b", "generator":"g1", "latency_seconds":2},
        {"response_id":"3", "gold_label":"UNSUPPORTED", "predicted_label":"UNSUPPORTED", "source_id":"c", "generator":"g2", "latency_seconds":3},
        {"response_id":"4", "gold_label":"UNSUPPORTED", "predicted_label":"INVALID", "source_id":"d", "generator":"g2", "latency_seconds":4},
    ]


def test_first_line_case_insensitive_parser():
    assert b.parse_prediction(' SUPPORTED\n') == 'SUPPORTED'
    assert b.parse_prediction('UNSUPPORTED') == 'UNSUPPORTED'
    assert b.parse_prediction('SUPPORTED\nThe evidence is clear') == 'SUPPORTED'
    assert b.parse_prediction('UNsupported\n\nExplanation starts here') == 'UNSUPPORTED'
    assert b.parse_prediction('\n \n  supported   \nextra') == 'SUPPORTED'
    for bad in ['SUPPORTED.', 'It is SUPPORTED', 'SUPPORTED or UNSUPPORTED', '',
                'Maybe', 'NOT SUPPORTED', 'The answer is UNSUPPORTED',
                'because...\nUNSUPPORTED', 'UNSUPPORTED: explanation']:
        assert b.parse_prediction(bad) == 'INVALID'


def test_metrics_invalid_count_as_errors():
    m = b.classification_metrics(sample_predictions())
    assert m['n'] == 4 and m['invalid_count'] == 1 and m['accuracy'] == pytest.approx(.5)
    assert m['by_label']['UNSUPPORTED']['recall'] == pytest.approx(.5)
    assert m['by_label']['SUPPORTED']['recall'] == pytest.approx(.5)
    assert m['by_label']['SUPPORTED']['precision'] == 1.0
    assert m['by_label']['UNSUPPORTED']['precision'] == .5
    assert m['macro_f1'] == pytest.approx((2/3 + .5)/2)


def test_metrics_all_invalid():
    m = b.classification_metrics([{'gold_label':'SUPPORTED','predicted_label':'INVALID'}])
    assert m['accuracy'] == 0 and m['invalid_count'] == 1
    assert m['macro_f1'] == 0.0


def test_empty_metrics():
    m = b.classification_metrics([])
    assert m['n'] == 0 and m['accuracy'] is None


def test_majority_learned_from_train_not_val():
    train = [dict(split='train', quality='good', label='SUPPORTED')] * 3 + [dict(split='train', quality='good', label='UNSUPPORTED')]
    val = [dict(label='UNSUPPORTED')] * 4
    r = b.majority_reference(train, val, 'good')
    assert r['predicted_constant'] == 'SUPPORTED'
    assert r['validation_metrics']['accuracy'] == 0
    assert r['validation_metrics']['by_label']['UNSUPPORTED']['recall'] == 0


def test_majority_quality_filter():
    train = [dict(split='train', quality='good', label='SUPPORTED'), dict(split='train', quality='truncated', label='UNSUPPORTED')] * 5
    r = b.majority_reference(train, [dict(label='SUPPORTED')], 'good')
    assert r['train_label_counts'] == {'SUPPORTED': 5}


def test_balanced_smoke_deterministic_and_varied():
    rows = [dict(id=str(i), source_id=str(i), model=f'g{i%3}', label=b.LABELS[i%2]) for i in range(60)]
    a = b.balanced_smoke(rows, 12)
    assert a == b.balanced_smoke(rows, 12)
    assert len(a) == 12 and len({r['id'] for r in a}) == 12
    assert set(r['model'] for r in a) == {'g0','g1','g2'}


def test_build_validation_excludes_test_and_bad_quality():
    m = [dict(id='1', source_id='a', split='val', label='SUPPORTED', quality='good', model='g'),
         dict(id='2', source_id='b', split='val', label='UNSUPPORTED', quality='incorrect_refusal', model='g'),
         dict(id='3', source_id='c', split='test', label='UNSUPPORTED', quality='good', model='g')]
    r = {str(i): dict(response='answer') for i in range(1,4)}
    s = {key: {'source_info':{'question':'q','passages':'evidence'}} for key in ('a','b','c')}
    assert [x['id'] for x in b.build_validation_rows(m,r,s,'good')] == ['1']
    assert {x['id'] for x in b.build_validation_rows(m,r,s,'all')} == {'1','2'}


def make_integrity_fixture(monkeypatch):
    monkeypatch.setattr(b, 'EXPECTED_FILTERED_COUNTS', {'train': 2, 'val': 1, 'test': 1})
    monkeypatch.setattr(b, 'EXPECTED_RAW_HASHES', {'response.jsonl':'a','source_info.jsonl':'b'})
    manifest = [
        dict(id='1',source_id='a',split='train',official_split='train',model='g1',quality='good',label='SUPPORTED'),
        dict(id='2',source_id='b',split='train',official_split='train',model='g1',quality='good',label='UNSUPPORTED'),
        dict(id='3',source_id='c',split='val',official_split='train',model='g1',quality='good',label='SUPPORTED'),
        dict(id='4',source_id='d',split='test',official_split='test',model='g1',quality='good',label='UNSUPPORTED'),
    ]
    source = {s:{'task_type':'QA'} for s in 'abcd'}
    response = {row['id']:{'source_id':row['source_id'], 'split':row['official_split'],
                        'model':'g1', 'quality':'good', 'labels': [] if row['label']=='SUPPORTED' else [dict(label_type='x')]} for row in manifest}
    filter_summary = {'test_unchanged':True, 'status':'REVIEWED_CANDIDATES_ONLY', 'response_counts_after':{'train':2,'val':1,'test':1}}
    audit_report = {'automated_checks_passed':True,'provenance':{'raw_sha256':{'response.jsonl':'a','source_info.jsonl':'b'}}}
    hashes = {'response.jsonl':'a','source_info.jsonl':'b'}
    return manifest, response, source, filter_summary, audit_report, hashes


def test_manifest_integrity_happy_path(monkeypatch):
    fixture = make_integrity_fixture(monkeypatch)
    assert b.verify_manifest(*fixture)['counts_by_split'] == {'train':2,'val':1,'test':1}


def test_manifest_rejects_changed_gold_label(monkeypatch):
    fixture = make_integrity_fixture(monkeypatch)
    fixture[0][0]['label'] = 'UNSUPPORTED'
    with pytest.raises(ValueError, match='Label was changed'):
        b.verify_manifest(*fixture)


def test_manifest_rejects_test_in_train(monkeypatch):
    fixture = make_integrity_fixture(monkeypatch)
    fixture[0][0]['split'] = 'test'
    with pytest.raises(ValueError):
        b.verify_manifest(*fixture)


def test_manifest_rejects_wrong_source(monkeypatch):
    fixture = make_integrity_fixture(monkeypatch)
    fixture[0][0]['source_id'] = 'd'
    with pytest.raises(ValueError, match='source/task mismatch'):
        b.verify_manifest(*fixture)


def test_resume_rejects_changed_config(tmp_path):
    d = tmp_path
    (d/'run_config.json').write_text(json.dumps({'a':1}))
    (d/'predictions.jsonl').write_text(json.dumps({'response_id':'x','gold_label':'SUPPORTED'})+'\n')
    with pytest.raises(ValueError, match='Config/dataset/code changed'):
        z.load_previous(d, {'a':2,'selected_response_ids':['x']}, True)


def test_resume_rejects_missing_predictions(tmp_path):
    with pytest.raises(ValueError, match='no predictions'):
        z.load_previous(tmp_path, {'selected_response_ids':[]}, True)


def test_resume_accepts_ordered_prefix(tmp_path):
    d = tmp_path
    config={'a':1, 'selected_response_ids':['x','y']}
    (d/'run_config.json').write_text(json.dumps(config))
    (d/'predictions.jsonl').write_text(json.dumps({'response_id':'x','gold_label':'SUPPORTED'})+'\n')
    assert len(z.load_previous(d, config, True)) == 1


def test_resume_rejects_wrong_order(tmp_path):
    d = tmp_path
    config={'a':1, 'selected_response_ids':['x','y']}
    (d/'run_config.json').write_text(json.dumps(config))
    (d/'predictions.jsonl').write_text(json.dumps({'response_id':'y','gold_label':'SUPPORTED'})+'\n')
    with pytest.raises(ValueError, match='ordered prefix'):
        z.load_previous(d, config, True)


def test_token_lengths_counts_input_ids_and_refuses_truncation():
    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert len(messages) == 2  # no assistant gold label included
            return {'input_ids': list(range(100))}
    records = [{'id':'x','source_id':'s','model':'g','quality':'good','label':'UNSUPPORTED',
                'question':'question','context':'evidence','answer':'answer'}]
    prompts, lengths = z.build_prompts(records, FakeTokenizer(), 1152)
    assert lengths == [100] and len(prompts[0]) == 2
    with pytest.raises(ValueError, match='outside allowed'):
        z.build_prompts(records, FakeTokenizer(), 60)


def test_aggregate_includes_generator_metrics():
    p=sample_predictions()
    reference={'predicted_constant':'SUPPORTED','train_label_counts':{},'validation_metrics':b.classification_metrics(p)}
    report=b.aggregate_report(p,reference,sample_run=True,bootstrap_reps=10)
    assert report['status']=='SMOKE_ONLY' and set(report['generator_metrics'])=={'g1','g2'}
    assert report['cluster_bootstrap']['source_groups'] == 4
    assert 'Macro-F1' in b.markdown_report(report)


def test_filter_transition_preserves_retained_rows_and_whole_groups():
    before = [dict(id=str(i), source_id=sid, split=part, label='SUPPORTED')
              for i, (sid, part) in enumerate([('a','train'),('a','train'), ('b','train'),('b','train'),('c','val'),('c','val'),('d','test')])]
    after = [r for r in before if r['source_id'] != 'b']
    summary = {'responses_excluded':2,'excluded_sources':1,'source_groups_excluded':{'train':1}}
    assert b.verify_filter_transition(before, after, summary) == {'responses_removed':2,'sources_removed':1}


def test_filter_transition_rejects_reassignment():
    before = [dict(id='a', source_id='s', split='train', label='SUPPORTED')]
    after = [dict(id='a', source_id='s', split='val', label='SUPPORTED')]
    with pytest.raises(ValueError, match='changed retained response'):
        b.verify_filter_transition(before,after,{'responses_excluded':0,'excluded_sources':0,'source_groups_excluded':{}})


def test_filter_transition_rejects_partial_group_removal():
    before = [dict(id='1',source_id='a',split='train'),dict(id='2',source_id='a',split='train'),
              dict(id='3',source_id='b',split='test')]
    after = [before[1],before[2]]
    with pytest.raises(ValueError, match='Partial source group'):
        b.verify_filter_transition(before,after,{'responses_excluded':1,'excluded_sources':1, 'source_groups_excluded':{'train':1}})


def test_resume_before_first_prediction(tmp_path):
    config={'selected_response_ids':['x']}
    (tmp_path/'run_config.json').write_text(json.dumps(config))
    assert z.load_previous(tmp_path,config,True)==[]


def test_saved_run_rescore_preserves_raw_and_gold(tmp_path):
    from rescore_zero_shot import rescore_run
    source = tmp_path / 'old'
    source.mkdir()
    config = {'split':'val', 'sample_run':True, 'selected_response_ids':['a','b'],
              'max_new_tokens':12}
    (source/'run_config.json').write_text(json.dumps(config))
    originals = [
        dict(response_id='a',source_id='s1',generator='g',gold_label='SUPPORTED',
             predicted_label='INVALID',raw_generation='SUPPORTED\nThe evidence...',
             latency_seconds=.5,output_tokens=12),
        dict(response_id='b',source_id='s2',generator='g',gold_label='UNSUPPORTED',
             predicted_label='INVALID',raw_generation='UNsupported\nThe evidence...',
             latency_seconds=.3,output_tokens=12),
    ]
    (source/'predictions.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in originals))
    majority = {'predicted_constant':'SUPPORTED','train_label_counts':{'SUPPORTED':1},
                'validation_metrics':b.classification_metrics([
                    {'gold_label':r['gold_label'],'predicted_label':'SUPPORTED'} for r in originals])}
    (source/'baseline_report.json').write_text(json.dumps({'majority_training_baseline':majority}))
    target = tmp_path / 'rescored'
    report = rescore_run(source, target, bootstrap_reps=10)
    assert report['metrics']['accuracy'] == 1
    assert report['metrics']['invalid_count'] == 0
    assert report['rescoring']['strict_whole_response_compliant_count'] == 0
    assert report['rescoring']['generation_token_cap_reached_count'] == 2
    stored = [json.loads(line) for line in (target/'predictions.jsonl').read_text().splitlines()]
    assert [r['predicted_label'] for r in stored] == ['SUPPORTED','UNSUPPORTED']
    assert [r['original_predicted_label'] for r in stored] == ['INVALID','INVALID']
    assert (source/'predictions.jsonl').read_text() == ''.join(json.dumps(row)+'\n' for row in originals)
    with pytest.raises(FileExistsError):
        rescore_run(source, target)


def test_rescore_rejects_missing_or_reordered_rows(tmp_path):
    from rescore_zero_shot import rescore_run
    source = tmp_path / 'source'
    source.mkdir()
    (source/'run_config.json').write_text(json.dumps({'split':'val', 'sample_run':True,
        'selected_response_ids':['a','b']}))
    (source/'predictions.jsonl').write_text(json.dumps({'response_id':'b'})+'\n')
    (source/'baseline_report.json').write_text(json.dumps({'majority_training_baseline':{}}))
    with pytest.raises(ValueError, match='Predictions do not match'):
        rescore_run(source, tmp_path/'target')


def test_aggregate_records_strict_format_separately_from_first_line():
    rows = [dict(response_id='1', gold_label='SUPPORTED', predicted_label='SUPPORTED',
                 source_id='s1', generator='g', latency_seconds=.1,
                 raw_generation='SUPPORTED\nWhy...'),
            dict(response_id='2', gold_label='UNSUPPORTED', predicted_label='UNSUPPORTED',
                 source_id='s2', generator='g', latency_seconds=.1,
                 raw_generation='UNSUPPORTED')]
    baseline = {'predicted_constant':'SUPPORTED', 'train_label_counts':{},
                'validation_metrics':b.classification_metrics(rows)}
    r = b.aggregate_report(rows, baseline, sample_run=True, bootstrap_reps=10)
    assert r['output_format']['whole_response_exact_label_rate'] == .5
    assert r['output_format']['first_line_label_rate'] == 1
