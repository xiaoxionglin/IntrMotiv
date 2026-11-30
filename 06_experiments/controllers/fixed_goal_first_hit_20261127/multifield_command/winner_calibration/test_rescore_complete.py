"""Small portable full-recovery fixtures for both certified cohort layouts."""
import csv
import gzip
import hashlib
from io import StringIO
from itertools import product
import json

import numpy as np
import pytest

from calibrate import file_hash
from rescore_native import analyze, read_complete
from hpc_runs.first_hit_control.aggregate_evaluation import AGGREGATE_SCHEMA, COMPLETED_STATUS, JOINT_COHORT, REUSED_COHORT


def write_json(path,value):
    path.write_text(json.dumps(value)+'\n')


def make_fixture(root,cohort_name):
    cohort = JOINT_COHORT if cohort_name=='original' else REUSED_COHORT
    native, calibration = root/'native',root/'calibration'
    (native/'aggregate').mkdir(parents=True)
    (native/'fields').mkdir()
    calibration.mkdir()
    atlas = calibration/'winner_atlas.npz'
    np.savez(atlas, full_components=np.ones((19,19,2),np.int16),full_eligible=np.ones(2,bool),
             full_occupancy=np.ones((19,19),np.int16))
    write_json(calibration/'parity.json',dict(inputs=dict(checkpoint='donor',source_config='cfg',common_panel_fields='reference')))
    write_json(calibration/'summary.json',dict(parity_sha256=file_hash(calibration/'parity.json'),atlas_sha256=file_hash(atlas)))
    source_receipt = {} if cohort==JOINT_COHORT else dict(schema='intrmotiv/reused-control-evaluation/v1',imported_control={})
    agg = native/'aggregate/aggregate.json'
    write_json(agg,dict(schema=AGGREGATE_SCHEMA, status=COMPLETED_STATUS[cohort], cohort_contract=cohort,
                       identities=dict(cohort_contract=cohort, source_checkpoint_sha256='donor',source_config_sha256='cfg',
                                       goal_vocabulary=[0,1],observed_targets=[0,1],config=dict(repeats=1)),
                       source_partition=[[0],[1]],input_receipts=[source_receipt,source_receipt]))
    events = StringIO(newline='')
    writer = csv.DictWriter(events,fieldnames='policy source repeat command goal outcome x y heading field_status'.split())
    writer.writeheader()
    counts = dict(initial=0,hit=0)
    for policy,s,c,g in product(('source','first_hit'),range(2),range(2),range(2)):
        outcome = 'initial' if s==g else 'hit'
        counts[outcome]+=1
        writer.writerow(dict(policy=policy,source=s,repeat=0,command=c,goal=g,outcome=outcome,x=150,y=150,heading=0,
                             field_status='outside_half_peak'))
    raw = events.getvalue().encode()
    raw_sha=hashlib.sha256(raw).hexdigest()
    (native/'fields/first_events.csv.gz').write_bytes(gzip.compress(raw,mtime=0))
    write_json(native/'fields/summary.json',dict(schema='intrmotiv/first-winner-field-arrivals/v1',cohort=cohort,
               input_sha256={'/remote/aggregate/aggregate.json':file_hash(agg),'/remote/field_audit.json':'audit',
                             '/remote/place_fields.npz':'reference'},events_sha256=raw_sha,declared_paths=8,path_goal_outcomes=counts))
    names=('aggregate/aggregate.json','fields/summary.json','fields/first_events.csv.gz')
    receipt=dict(schema='intrmotiv/recovered-full-analysis/v1',cohort=cohort_name,uncompressed_events_sha256=raw_sha,
                 outputs={name:dict(bytes=(native/name).stat().st_size,sha256=file_hash(native/name)) for name in names})
    write_json(native/'retrieval.json',receipt)
    return native,calibration,cohort


@pytest.mark.parametrize('cohort_name',['original','stationary'])
def test_both_complete_receipts_and_rejections(tmp_path,cohort_name):
    native,calibration,cohort=make_fixture(tmp_path,cohort_name)
    output=tmp_path/'scores'
    analyze(calibration,native,output)
    scores=json.loads((output/'summary.json').read_text())
    assert scores['panel']==cohort and scores['sources']==[0,1]
    assert scores['native_receipt_sha256']==file_hash(native/'retrieval.json')
    own=[row for row in scores['totals'] if row['category']=='requested_noninitial']
    assert all(row['events']==row['mapped_component']==2 and row['frozen_amplitude_mapped']==0 for row in own)
    receipt=json.loads((native/'retrieval.json').read_text())
    receipt['uncompressed_events_sha256']='bad'
    write_json(native/'retrieval.json',receipt)
    with pytest.raises(ValueError,match='Decompressed event bytes'):
        read_complete(native)
    receipt['cohort']='original' if cohort_name=='stationary' else 'stationary'
    write_json(native/'retrieval.json',receipt)
    with pytest.raises(ValueError,match='disagrees with its completed aggregate'):
        read_complete(native)
    with (native/'fields/first_events.csv.gz').open('ab') as stream:
        stream.write(b'changed')
    with pytest.raises(ValueError,match='disagrees with its receipt'):
        read_complete(native)
