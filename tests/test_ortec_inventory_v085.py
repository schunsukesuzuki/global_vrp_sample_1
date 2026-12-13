import numpy as np
import pytest
from app import ortec_inventory_v085 as m

STEM='ORTEC-VRPTW-ASYM-1234abcd-d1-n2-k2'
SAMPLE=('NAME : '+STEM+'\nCOMMENT : ORTEC\nTYPE : VRPTW\nDIMENSION : 3\n'
        'EDGE_WEIGHT_TYPE : EXPLICIT\nVEHICLES : 2\nEDGE_WEIGHT_FORMAT : FULL_MATRIX\nCAPACITY : 10\n'
        'EDGE_WEIGHT_SECTION\n0 3 8\n4 0 2\n6 5 0\nNODE_COORD_SECTION\n1 3907 7843\n2 4000 7000\n3 5000 6000\n'
        'DEMAND_SECTION\n1 0\n2 5\n3 6\nDEPOT_SECTION\n1\n-1\nSERVICE_TIME_SECTION\n1 0\n2 2\n3 3\n'
        'TIME_WINDOW_SECTION\n1 0 30\n2 4 20\n3 10 20\nEOF\n')

def parse(s=SAMPLE):
    return m.read_instance(s.encode(),STEM)

def test_source_preserved():
    p=parse()
    assert p['coords'][0].tolist()==[3907,7843]
    assert p['matrix'].tolist()==[[0,3,8],[4,0,2],[6,5,0]]
    assert p['vehicles_header']==2 and p['customers']==2
    assert p['windows'][2].tolist()==[10,20]

def test_diagnostics():
    d=m.describe(parse())
    assert d['asymmetric'] and not d['coords_within_lat_lon_bounds']
    assert d['total_demand']==11 and d['capacity_lower_bound']==2
    assert d['single_customer_infeasible_count']==0

@pytest.mark.parametrize('old,new',[('0 3 8','0 3'),('2 5\n3 6','3 5\n2 6'),('VEHICLES : 2','VEHICLES : 3'),('2 4 20','2 20 4'),('DEPOT_SECTION\n1\n-1','DEPOT_SECTION\n2\n-1')])
def test_reject_invalid(old,new):
    with pytest.raises(ValueError):parse(SAMPLE.replace(old,new))

def test_reject_unknown_section():
    with pytest.raises(ValueError):parse(SAMPLE.replace('EOF','RELEASE_TIME_SECTION\n1 0\nEOF'))

def test_blob_identity(tmp_path):
    data=b'abc';p=tmp_path/'x';p.write_bytes(data)
    e={'path':'x','bytes':3,'git_blob_sha1':'f2ba8f84ab5c1bce84a7b441cb1959cfc7093b7f'}
    assert m.checked_bytes(tmp_path,e)==data
    p.write_bytes(b'abd')
    with pytest.raises(ValueError):m.checked_bytes(tmp_path,e)

def test_permuted_screen():
    p=parse();a=m.describe(p);order=[0,2,1]
    for k in ('coords','demand','service','windows'):p[k]=p[k][order]
    p['matrix']=p['matrix'][np.ix_(order,order)]
    b=m.describe(p)
    assert a['sorted_node_screen_sha256']==b['sorted_node_screen_sha256']
    assert a['semantic_sha256']!=b['semantic_sha256']
