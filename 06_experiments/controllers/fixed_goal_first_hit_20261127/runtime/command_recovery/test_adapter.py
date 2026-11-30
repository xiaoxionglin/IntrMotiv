"""Qualify the recovery algorithm with the original evaluator and a deterministic fake engine."""
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import json

import pytest
import torch

import adapter as recovery
from hpc_runs.first_hit_control import dmlab_evaluate as original
from hpc_runs.test_first_hit_dmlab_evaluate import FakeAPI, FakeAdapter


def fixture(tmp_path, monkeypatch):
    model=FakeAdapter()
    representative=FakeAPI()
    cfg=original.EvaluationConfig(horizon=3,discovery_episodes=12,prefix_cap=5,repeats=3,max_sources=2,
                                  discovery_seed=41000,phase='full',focus_sources=(1,2))
    reference=original.MatchedFirstHitEvaluator(model,cfg,observed_targets=[0,1,2])
    expected_rows,summary=reference(representative)
    starts=reference.retained_starts
    anchor=tmp_path/'ref'
    anchor.mkdir()
    torch.save({1:starts[1]},anchor/'matched_starts.pt')
    work=tmp_path/'work'
    work.mkdir()
    plan=dict(reference=str(anchor),reference_starts_sha256=recovery.sha(anchor/'matched_starts.pt'),
              config=asdict(cfg),targets=[0,1,2],sources=[1,2],expected_frozen=summary['frozen_sha256_before'])
    recovery.write(work/'plan.json',plan)
    calls=[]
    def launch(w,p,callback):
        api=FakeAPI()
        result=callback(api,model,original)
        calls.append(api['decisions']())
        return result
    monkeypatch.setattr(recovery,'native',launch)
    return work,plan,starts,expected_rows,calls


def test_early_discovery_and_command_packets_equal_original(tmp_path,monkeypatch):
    work,plan,original_starts,rows,calls=fixture(tmp_path,monkeypatch)
    while not (work/'discovery').exists():
        recovery.discovery_chunk(work,plan)
    sealed=torch.load(work/'discovery/matched_starts.pt',weights_only=True)
    for s in (1,2):
        assert len(sealed[s])==3
        for old,new in zip(original_starts[s],sealed[s]):
            assert (old['seed'],old['prefix'],old['repeat'])==(new['seed'],new['prefix'],new['repeat'])
            assert original._same_signature(old['signature'],new['signature'])
    receipt=recovery.read(work/'discovery/receipt.json')
    assert len(receipt['scanned_seed_receipt_sha256'])<12
    assert receipt['sibling_signature_checks']==3
    assert receipt['physical_cost']['lower']==receipt['measured_unique_scan_decisions']
    scans=len(calls)
    recovery.discovery_chunk(work,plan)
    assert len(calls)==scans
    for s in (1,2):
        for r in range(3):
            for p in ('source','first_hit'):
                args=SimpleNamespace(work=work,source=s,repeat=r,policy=p,commands=[0,1,2])
                recovery.command_slice(args,plan)
                assert len(calls)==scans+1
                scans+=1
                recovery.command_slice(args,plan)
                assert len(calls)==scans
                for c in range(3):
                    key=(s,r,p,c)
                    path=recovery.block_path(work,key)
                    got=[json.loads(line) for line in (path/'trials.jsonl').read_text().splitlines()]
                    assert got==[row for row in rows if (row['source'],row['repeat'],row['policy'],row['command'])==key]
    selected=(1,0,'source',1)
    path=recovery.block_path(work,selected)
    (path/'trials.jsonl').write_text('{}')
    with pytest.raises(ValueError,match='binding'):
        recovery.command_slice(SimpleNamespace(work=work,source=1,repeat=0,policy='source',commands=[1]),plan)


def test_abort_keeps_previous_commands_and_counts_uncertain_cost(tmp_path,monkeypatch):
    work,plan,_,_,calls=fixture(tmp_path,monkeypatch)
    while not (work/'discovery').exists():
        recovery.discovery_chunk(work,plan)
    args=SimpleNamespace(work=work,source=2,repeat=0,policy='first_hit',commands=[0,1,2])
    original_execute=original.execute_trial
    ran=[]
    def interrupted(api,model,**kw):
        ran.append(kw['command'])
        if kw['command']==1:
            raise RuntimeError('native stop')
        return original_execute(api,model,**kw)
    monkeypatch.setattr(original,'execute_trial',interrupted)
    with pytest.raises(RuntimeError,match='native stop'):
        recovery.command_slice(args,plan)
    assert ran==[0,1]
    stamp=recovery.sha(recovery.block_path(work,(2,0,'first_hit',0))/'receipt.json')
    monkeypatch.setattr(original,'execute_trial',original_execute)
    recovery.command_slice(args,plan)
    assert recovery.sha(recovery.block_path(work,(2,0,'first_hit',0))/'receipt.json')==stamp
    assert recovery.cost_interval(work,'trial',2)['unfinished_attempts']==1
    assert recovery.cost_interval(work,'trial',2)['upper']>recovery.cost_interval(work,'trial',2)['lower']


def test_missing_endpoint_and_private_publication(tmp_path):
    target=tmp_path/'output'
    with pytest.raises(RuntimeError):
        with recovery.packet(target) as working:
            (working/'partial').write_text('x')
            raise RuntimeError()
    assert not target.exists()
    rows=recovery.missing_rows((13,2,'source',0),list(range(16)))
    assert len(rows)==16 and sum(r['commanded'] for r in rows)==1
    assert all(not r['issued'] and r['missing_reason']=='start_not_discovered' for r in rows)


def test_canonical_roundtrip_missing_fields_shared_cost_and_resume(tmp_path):
    """Synthetic schema-level fixture, including the no-start branch after all 96 seeds."""
    from hpc_runs.test_first_hit_aggregate_evaluation import AggregateEvaluationTests
    from hpc_runs.first_hit_control.aggregate_evaluation import read_shard
    template=AggregateEvaluationTests()
    template.setUp()
    try:
        ref=template.shard(0,missing=True)
        work=tmp_path/'work'
        goals=list(range(16))
        cfg=dict(phase='full',focus_sources=[12],repeats=3,horizon=256,discovery_episodes=96,
                 prefix_cap=512,discovery_seed=41000,preflight_targets=[],max_sources=4)
        checkpoint=tmp_path/'checkpoint'
        checkpoint.write_bytes(b'fixture')
        recovery.write(tmp_path/'config.json',{})
        m=recovery.read(ref/'pre_run_manifest.json')
        m.update(evaluation_config=cfg,decision_cap=350000,source_checkpoint=str(checkpoint),
                 source_checkpoint_sha256=recovery.sha(checkpoint),original_config_sha256=recovery.sha(tmp_path/'config.json'))
        m['fitted_metadata'].update(source_checkpoint_sha256=m['source_checkpoint_sha256'],
                                    source_config_sha256=m['original_config_sha256'])
        m['fitted_metadata']['layout']['goals']=16
        (ref/'pre_run_manifest.json').write_text(json.dumps(m))
        summary=recovery.read(ref/'summary.json')
        summary.update(config=cfg,source_panel=[12],declared_dg_vocabulary=goals,observed_targets=goals,
                       eligible_targets=goals,decisions=192,discovery_budget_exhausted=False)
        summary['eligibility']['layout']['goals']=16
        with (ref/'trials.jsonl').open('w') as f:
            for r in range(3):
                for p in ('source','first_hit'):
                    for c in goals:
                        for row in recovery.missing_rows((12,r,p,c),goals):
                            f.write(json.dumps(row)+'\n')
        torch.save({},ref/'matched_starts.pt')
        summary.update(trials_sha256=recovery.sha(ref/'trials.jsonl'),matched_starts_sha256=recovery.sha(ref/'matched_starts.pt'))
        (ref/'summary.json').write_text(json.dumps(summary))
        arg=SimpleNamespace(work=work,reference=ref,reference_sha256=recovery.sha(ref/'summary.json'),run_dir=tmp_path,sources=[13])
        recovery.prepare(arg)
        recovery.prepare(arg)
        plan=recovery.checked_plan(work)
        for seed in range(41000,41096):
            with recovery.packet(work/'seeds'/str(seed)) as tmp:
                torch.save({},tmp/'starts.pt')
                recovery.write(tmp/'receipt.json',dict(binding=[recovery.sha(work/'plan.json'),seed],
                    files={'starts.pt':recovery.sha(tmp/'starts.pt')},steps=2,anchor_checks=[]))
            a=recovery.note_attempt(work,'discovery',[seed],512)
            recovery.finish_attempt(a,2)
        recovery.discovery_chunk(work,plan)
        for r in range(3):
            for p in ('source','first_hit'):
                for c in (0,8):
                    recovery.command_slice(SimpleNamespace(work=work,source=13,repeat=r,policy=p,commands=goals[c:c+8]),plan)
        out=tmp_path/'source13'
        args=SimpleNamespace(work=work,source=13,output=out)
        recovery.finalize(args,plan)
        recovery.finalize(args,plan)
        completed=read_shard(out)
        assert completed.identity==read_shard(ref).identity
        assert len(completed.rows)==2*3*16**2
        assert not any(r['issued'] for r in completed.rows)
        costs=recovery.read(out/'recovery_receipt.json')['costs']
        assert costs['reference_discovery_decisions']==costs['shared_scan_decisions']==192
        assert costs['trial_decisions']==0 and completed.summary['decisions']==192
    finally:
        template.doCleanups()
