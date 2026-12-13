import json
import pytest
from app import dataset_v3_sweep as s

def test_provenance_pins(tmp_path):
    p=tmp_path/'manifest.json'
    p.write_text('{}')
    (tmp_path/'config.json').write_text('{}')
    m={'manifest_sha256_self':'v2'}
    v3={'manifest_sha256_self':'v3'}
    q=s.provenance(tmp_path,m,{},v3,p)
    assert q['v3_proposal_sha256']==s.PIN_PROPOSAL
    assert q['v3_plan_digest']==s.PIN_PLAN
    assert q['v3_self_sha256']=='v3'

def test_unfrozen_manifest_rejected(tmp_path):
    d=tmp_path/'fleet_selections';d.mkdir()
    (d/'frozen_dataset_v3.json').write_text(json.dumps({'version':'0.8.4','dataset_version':3,'status':'REVIEW_REQUIRED'}))
    with pytest.raises(ValueError,match='frozen v3 required'):
        s.frozen(tmp_path,tmp_path,{})

def test_modified_manifest_rejected(tmp_path):
    d=tmp_path/'fleet_selections';d.mkdir()
    (d/'frozen_dataset_v3.json').write_text(json.dumps({'version':'0.8.4','dataset_version':3,'status':'FROZEN_EXPLORATORY','manifest_sha256_self':'wrong'}))
    with pytest.raises(ValueError,match='v3 self digest mismatch'):
        s.frozen(tmp_path,tmp_path,{})

def test_unreviewed_manifest_rejected(tmp_path):
    d=tmp_path/'fleet_selections';d.mkdir()
    m={'version':'0.8.4','dataset_version':3,'status':'FROZEN_EXPLORATORY','proposal_sha256':'wrong','plan':{},'verification_evidence':[],'source':{}}
    m['manifest_sha256_self']=s.de.digest(m)
    (d/'frozen_dataset_v3.json').write_text(json.dumps(m))
    with pytest.raises(ValueError,match='reviewed proposal'):
        s.frozen(tmp_path,tmp_path,{})

def test_evaluation_cannot_be_relabeled_train(tmp_path):
    row={'case_id':'pb-0001','v3_role':'new_evaluation','v3_group_id':'pb-0001'}
    r={'case_id':'pb-0001','status':'VERIFIED','v3_role':'new_train','group_id':'pb-0001'}
    with pytest.raises(ValueError,match='role/status'):
        s.validate_case(tmp_path,row,r,tmp_path,{})
