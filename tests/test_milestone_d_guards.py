"""Offline regression checks for the frozen RAGTruth heldout protocol."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import freeze_qa_protocol as freeze
import validation_error_audit as audit
import evaluate_heldout as heldout


def sample_predictions(n=729):
    out=[]
    for i in range(n):
        gold = "UNSUPPORTED" if i % 3 == 0 else "SUPPORTED"
        pred = gold if i % 7 != 0 else ("SUPPORTED" if gold == "UNSUPPORTED" else "UNSUPPORTED")
        out.append({"response_id":f"r{i:04}","source_id":f"s{i//6:04}",
                    "generator":f"gen{i%6}","gold_label":gold,"predicted_label":pred,
                    "input_tokens":300 + (i%9)*70,"quality":"good","raw_generation":pred,
                    "latency_seconds":0.2})
    return out


def test_label_outcomes():
    expected={('UNSUPPORTED','UNSUPPORTED'):'TP_unsupported',
              ('UNSUPPORTED','SUPPORTED'):'FN_missed_unsupported',
              ('UNSUPPORTED','INVALID'):'FN_missed_unsupported',
              ('SUPPORTED','SUPPORTED'):'TN_supported',
              ('SUPPORTED','UNSUPPORTED'):'FP_false_alarm',
              ('SUPPORTED','INVALID'):'FP_false_alarm'}
    for (gold,pred),out in expected.items():
        assert audit.outcome({'gold_label':gold,'predicted_label':pred}) == out


@pytest.mark.parametrize('tokens,expected',[(20,'under_512'),(511,'under_512'),
                                                (512,'512_to_767'),(767,'512_to_767'),
                                                (768,'768_plus'),(1152,'768_plus')])
def test_length_bins(tokens,expected):
    assert audit.length_bin(tokens) == expected


def test_sampling_deterministic_and_source_diverse():
    records=sample_predictions(729)
    a=audit.source_diverse_sample(records, 30)
    b=audit.source_diverse_sample(records, 30)
    assert a == b and len(a) == 30
    assert len({r['source_id'] for r in a}) == 30


def test_audit_rejects_wrong_population():
    with pytest.raises(ValueError, match='729'):
        audit.audit(sample_predictions(728), {}, {})


def test_audit_excludes_official_test():
    records=sample_predictions(729)
    responses={r['response_id']:{'source_id':r['source_id'],'response':'Answer','split':'train'} for r in records}
    sources={r['source_id']:{'source_info':{'passages':'Evidence','question':'Question'}} for r in records}
    responses[records[0]['response_id']]['split']='test'
    with pytest.raises(ValueError, match='original RAGTruth train'):
        audit.audit(records, responses, sources)


def test_audit_integrity_and_blank_manual_categories():
    records=sample_predictions(729)
    responses={r['response_id']:{'source_id':r['source_id'],'response':'Answer','split':'train'} for r in records}
    sources={r['source_id']:{'source_info':{'passages':'Evidence','question':'Question'}} for r in records}
    summary,review=audit.audit(records,responses,sources)
    assert summary['n']==729
    assert sum(summary['outcomes'].values())==729
    assert set(summary['outcomes'])=={'TP_unsupported','TN_supported','FP_false_alarm','FN_missed_unsupported'}
    assert all(r['manual_error_category']=='' for r in review)
    assert all(r['evidence']=='Evidence' for r in review)


def test_lock_rejects_modified_file(tmp_path,monkeypatch):
    file=tmp_path/'weights.safetensors'
    file.write_bytes(b'original')
    lock_path=tmp_path/'experiment_lock.json'
    monkeypatch.setattr(freeze,'LOCK_PATH',lock_path)
    monkeypatch.setattr(freeze,'immutable_paths',lambda: [file])
    lock={'status':'FROZEN_BEFORE_OFFICIAL_TEST','lock_version':1,
          'heldout_protocol':{'modes':['base4bit','adapter'],'population':900},
          'sha256':freeze.fingerprint([file])}
    lock_path.write_text(json.dumps(lock))
    assert freeze.verify_lock(lock_path)==lock
    file.write_bytes(b'altered')
    with pytest.raises(ValueError,match='changed'):
        freeze.verify_lock(lock_path)


def test_lock_rejects_path_injection(tmp_path,monkeypatch):
    file=tmp_path/'f';file.write_bytes(b'x')
    lock_path=tmp_path/'lock.json'
    monkeypatch.setattr(freeze,'LOCK_PATH',lock_path)
    monkeypatch.setattr(freeze,'immutable_paths',lambda: [file])
    lock={'status':'FROZEN_BEFORE_OFFICIAL_TEST','lock_version':1,
          'heldout_protocol':{'modes':['base4bit','adapter'],'population':900},
          'sha256':{}}
    lock_path.write_text(json.dumps(lock))
    with pytest.raises(ValueError,match='file set'):
        freeze.verify_lock(lock_path)


def test_test_preflight_resists_altered_ids(tmp_path,monkeypatch):
    pre=tmp_path/'preflight.json'
    monkeypatch.setattr(heldout,'PRE_FILE',pre)
    ids=[f'r{i}' for i in range(900)]
    lengths=[400]*899+[970]
    state={'status':'PASS_NO_INFERENCE','experiment_lock_sha256':'hash',
           'n':900,'source_groups':150,'max_tokens':970,'min_tokens':400,
           'ordered_ids_sha256':heldout._ids_hash(ids)}
    pre.write_text(json.dumps(state))
    assert heldout.verify_preflight('hash',lengths,ids)==state
    with pytest.raises(ValueError,match='mismatch'):
        heldout.verify_preflight('hash',lengths,list(reversed(ids)))
    with pytest.raises(ValueError,match='mismatch'):
        heldout.verify_preflight('another-hash',lengths,ids)
    with pytest.raises(ValueError,match='mismatch'):
        heldout.verify_preflight('hash',lengths[:-1]+[1152],ids)


def test_test_report_requires_original_quality_and_invalid_errors():
    records=sample_predictions(900)
    records[0]['predicted_label']='INVALID'
    records[0]['quality']='truncated'
    # 900 responses grouped in 150 distinct sources, as on official test.
    summary=heldout.make_report(records,'adapter')
    assert summary['n']==900
    assert summary['source_groups']==150
    assert summary['metrics']['invalid_count']==1
    assert summary['quality_metrics']['truncated']['n']==1
    assert sum(v['n'] for v in summary['quality_metrics'].values())==900


def test_test_config_has_frozen_protocol(monkeypatch):
    monkeypatch.setattr(heldout,'version',lambda _:'test-version')
    monkeypatch.setattr(heldout,'sha256_file',lambda _:'frozen-test-hash')
    rows=[{'id':f'r{i}'} for i in range(900)]
    conf=heldout.make_config('base4bit',rows,'lock-hash',{'manifest':'sha'},None)
    assert conf['split']=='test' and conf['quality']=='all' and conf['n']==900
    assert conf['generation']=={'do_sample':False,'use_cache':True,'max_new_tokens':12}
    assert not conf['truncate'] and conf['experiment_lock_sha256']=='lock-hash'
    assert conf['selected_response_ids']==[r['id'] for r in rows]
