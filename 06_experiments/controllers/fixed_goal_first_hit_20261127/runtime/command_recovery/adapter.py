"""Recover original DG commands from exactly reconstructed starts in fresh processes."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch


def sha(path):
    with Path(path).open('rb') as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda:f.read(1<<20),b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open('x') as f:
        json.dump(value,f,indent=2,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def syncdir(path):
    fd = os.open(path,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextmanager
def packet(destination):
    """Publish a new, complete directory on the same filesystem in one rename."""
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent,prefix='.unpublished-') as tmp:
        work = Path(tmp)/'packet'
        work.mkdir()
        yield work
        for f in work.iterdir():
            if f.is_file():
                with f.open('rb') as stream:
                    os.fsync(stream.fileno())
        syncdir(work)
        work.rename(destination)
        syncdir(destination.parent)


@contextmanager
def lock(work,key):
    root = work/'locks'
    root.mkdir(exist_ok=True)
    with (root/key).open('a+b') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        yield


def note_attempt(work,kind,key,upper):
    base = work/'attempts'
    base.mkdir(exist_ok=True)
    identifier = f"{os.environ.get('SLURM_JOB_ID','test')}_{os.getpid()}_{time.time_ns()}"
    with packet(base/identifier) as tmp:
        write(tmp/'start.json',dict(kind=kind,key=key,upper=upper))
    return base/identifier


def finish_attempt(attempt, decisions):
    if not 0<=decisions<=read(attempt/'start.json')['upper']:
        raise ValueError('Measured decisions exceed the native bound')
    with packet(attempt/'finished') as tmp:
        write(tmp/'record.json',dict(decisions=decisions))


def cost_interval(work,kind,source=None):
    exact = unknown = unfinished = 0
    for attempt in sorted((work/'attempts').glob('*')):
        rec = read(attempt/'start.json')
        if rec['kind']!=kind or (source is not None and rec['key'][0]!=source):
            continue
        end = attempt/'finished/record.json'
        if end.is_file():
            exact += read(end)['decisions']
        else:
            unknown += rec['upper']
            unfinished += 1
    return dict(lower=exact,upper=exact+unknown,unfinished_attempts=unfinished)


def prepare(args):
    from hpc_runs.first_hit_control.aggregate_evaluation import read_shard
    from hpc_runs.first_hit_control.provenance import audit_source_snapshots
    from hpc_runs.first_hit_control.reused_control import certify_retained_starts
    work, ref = args.work, args.reference.resolve(strict=True)
    if sha(ref/'summary.json')!=args.reference_sha256:
        raise ValueError('Reference summary hash mismatch')
    shard = read_shard(ref)
    summary, m = shard.summary, shard.manifest
    cfg = summary['config']
    goal_ids = list(range(16))
    if (cfg['phase']!='full' or cfg['repeats']!=3 or cfg['horizon']!=256 or cfg['discovery_seed']!=41000
            or cfg['discovery_episodes']!=96 or cfg['prefix_cap']!=512 or cfg['max_sources']!=4
            or summary['discovery_budget_exhausted'] or summary['eligible_targets']!=goal_ids
            or summary['observed_targets']!=goal_ids or len(set(args.sources))!=len(args.sources)
            or not set(args.sources)<=set(range(12,16)) or set(args.sources)&set(summary['source_panel'])
            or 'derived_from_command_recovery' in summary):
        raise ValueError('Expected the original sibling and a disjoint deferred source panel')
    if not audit_source_snapshots(ref/'source_snapshot')['current_sources_unchanged']:
        raise ValueError('Deployed scientific code no longer matches the archive')
    panel = torch.load(ref/'matched_starts.pt',weights_only=True,map_location='cpu')
    _, starts, _ = certify_retained_starts(shard,panel)
    trial_cost = sum(len(starts[r['source'],r['repeat']]['prefix'])+r['elapsed'] for r in shard.rows
                     if r['issued'] and r['commanded'])
    discovery = summary['decisions']-trial_cost
    maximum = (cfg['discovery_episodes']*cfg['prefix_cap'] +
               4*cfg['repeats']*2*len(goal_ids)*(cfg['prefix_cap']+cfg['horizon']))
    if not 0<discovery<=cfg['discovery_episodes']*cfg['prefix_cap'] or maximum>m['decision_cap']:
        raise ValueError('Reference does not certify logical budget sufficiency')
    run_dir = args.run_dir.resolve(strict=True)
    if sha(run_dir/'config.json')!=m['original_config_sha256']:
        raise ValueError('Run config differs from native donor')
    if work.exists():
        previous=checked_plan(work)
        if (previous['reference']!=str(ref) or previous['reference_sha256']!=args.reference_sha256
                or previous['sources']!=sorted(args.sources) or previous['run_dir']!=str(run_dir)
                or previous['original_discovery_decisions']!=discovery):
            raise ValueError('Existing recovery work is bound to a different plan')
        return
    with packet(work) as tmp:
        cfg_override = dict(m['evaluation_overrides'],dmlab_level_cache_path=str(work/'cache'))
        (tmp/'loader').mkdir()
        write(tmp/'loader/config.json',dict(read(run_dir/'config.json'),**cfg_override))
        record = dict(schema='intrmotiv/command-recovery-plan/v1',sources=sorted(args.sources),
          reference=str(ref),reference_sha256=args.reference_sha256,source_root=m['source_root'],run_dir=str(run_dir),
          reference_manifest_sha256=sha(ref/'pre_run_manifest.json'),reference_starts_sha256=sha(ref/'matched_starts.pt'),
          loader_sha256=sha(tmp/'loader/config.json'),adapter_sha256=sha(__file__),config=cfg,targets=goal_ids,
          original_discovery_decisions=discovery,original_joint_worst_case_decisions=maximum,
          original_guard=m['decision_cap'],expected_frozen=summary['frozen_sha256_before'])
        write(tmp/'plan.json',record)


def checked_plan(work):
    plan=read(work/'plan.json')
    ref=Path(plan['reference'])
    for f,value in ((ref/'pre_run_manifest.json',plan['reference_manifest_sha256']),
                    (ref/'summary.json',plan['reference_sha256']),(work/'loader/config.json',plan['loader_sha256']),
                    (Path(__file__),plan['adapter_sha256'])):
        if sha(f)!=value:
            raise ValueError(f'Changed scientific inputs: {f}')
    return plan


def authenticated_packet(path, binding):
    rec=read(path/'receipt.json')
    if rec['binding']!=binding or any(sha(path/name)!=v for name,v in rec['files'].items()):
        raise ValueError(f'Recovery packet differs from its binding: {path}')
    return rec


def native(work,plan,callback):
    """Load the byte-identical original actor, adapter and callback insertion from the anchor."""
    if not os.environ.get('SLURM_JOB_ID') or not work.is_relative_to(
            Path(os.environ.get('INTRMOTIV_WORKSPACE_ROOT','/work/classic/fr_xl1014-corridor-geometry'))):
        raise RuntimeError('Native execution requires the allocated NEMO workspace')
    ref=Path(plan['reference'])
    m=read(ref/'pre_run_manifest.json')
    root=Path(plan['source_root'])
    sys.path.insert(0,str(root))
    from hpc_runs.first_hit_control import dmlab_evaluate as d
    from hpc_runs.first_hit_control.replay_cli import load_fitted_adapter
    from hpc_runs.first_hit_control.eligibility import certify_slice_only_relabel
    from hpc_runs.first_hit_control.provenance import audit_source_snapshots
    if not Path(d.__file__).resolve().is_relative_to(root) or not audit_source_snapshots(ref/'source_snapshot')['current_sources_unchanged']:
        raise ValueError('Native worker must use the original frozen release and matching anchor sources')
    checkpoint = Path(m['source_checkpoint'])
    if sha(checkpoint)!=m['source_checkpoint_sha256']:
        raise ValueError('Changed checkpoint')
    adapter,metadata = load_fitted_adapter(Path(m['fitted_directory']),root,device='cpu')
    if metadata!=m['fitted_metadata'] or d.observed_replay_goals(metadata,len(plan['targets']))!=plan['targets']:
        raise ValueError('Fitted metadata or full replay-observed vocabulary differs')
    adapter.eval().requires_grad_(False)
    overrides = dict(m['evaluation_overrides'],dmlab_level_cache_path=str(work/'cache'))
    d.verify_source_config(Path(plan['run_dir'])/'config.json',metadata,overrides)
    patched = ref/'canonical_target_control_with_callback.py'
    if sha(patched)!=m['callback_source_sha256']:
        raise ValueError('Changed actual engine callback')
    import deepmind_lab
    deepmind_lab.set_runfiles_path(overrides['dmlab_runfiles_path'])
    spec=importlib.util.spec_from_file_location('intrmotiv_recovery_engine',patched)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    cfg,env,info,actor,cp,device=module.load_policy_env(work/'loader',m['decision_cap'],True,0,checkpoint)
    actor.eval().requires_grad_(False)
    def invoke(api):
        try:
            with torch.no_grad():
                if d._frozen_hashes(actor,adapter)!=plan['expected_frozen']:
                    raise ValueError('Original frozen states differ')
                cert=certify_slice_only_relabel(actor.core,actor.decoder,source_root=root,input_kind='canonical_core_output')
                if (json.dumps(cert,sort_keys=True)!=json.dumps(read(ref/'summary.json')['eligibility'],sort_keys=True)
                        or actor.action_space.n!=adapter.q_heads.main.out_features or env.num_agents!=1):
                    raise ValueError('Original actor/adapter interface differs')
                return callback(api,adapter,d)
        finally:
            api['close']()
    module.run_landmark_matched_interventions(cfg,env,info,actor,cp,device,m['decision_cap'],
                                              deterministic=True,first_hit_evaluator=invoke)


def gate_state(api,adapter,d,plan):
    if d._frozen_hashes(api['actor'],adapter)!=plan['expected_frozen']:
        raise ValueError('Recovered command changed frozen states')


def scan_seed(api,adapter,d,plan,panel,seed,anchors):
    cfg=plan['config']
    obs,state=api['fresh'](seed)
    actions=[]; additions={}; checked=[]
    rng=np.random.default_rng(seed)
    for _ in range(cfg['prefix_cap']):
        signature=api['signature'](obs,state)
        _,core,state=api['encode'](obs,state)
        winners=d._goal_ids(d.current_core_dg(api['actor'],core),'winner')
        for anchor in anchors:
            if len(anchor['prefix'])==len(actions):
                if (anchor['prefix']!=actions or anchor['source'] not in winners or
                        not d._same_signature(anchor['signature'],signature)):
                    raise ValueError('Earliest-prefix scan failed a retained sibling signature')
                checked.append([anchor['source'],anchor['repeat']])
        for s in winners:
            if s in panel and s not in additions and len(panel[s])<cfg['repeats']:
                additions[s]=dict(source=s,repeat=len(panel[s]),seed=seed,prefix=list(actions),signature=signature)
        if all(len(group)+(s in additions)==cfg['repeats'] for s,group in panel.items()):
            break
        action=int(rng.integers(api['actor'].action_space.n))
        obs,done=api['advance'](action)
        actions.append(action)
        if done:
            break
    gate_state(api,adapter,d,plan)
    return additions,checked,len(actions)


def discovery_state(work,plan):
    panel={s:[] for s in plan['sources']}
    cfg=plan['config']; records=[]
    for index in range(cfg['discovery_episodes']):
        seed=cfg['discovery_seed']+index
        path=work/'seeds'/str(seed)
        if not path.exists():
            break
        rec=authenticated_packet(path,[sha(work/'plan.json'),seed])
        additions=torch.load(path/'starts.pt',weights_only=True,map_location='cpu')
        for s,start in additions.items():
            if (s not in panel or start['source']!=s or start['repeat']!=len(panel[s]) or start['seed']!=seed
                    or len(panel[s])>=cfg['repeats']):
                raise ValueError('Chronological discovery prefix mismatch')
            panel[s].append(start)
        records.append(rec)
    done=all(len(v)==cfg['repeats'] for v in panel.values()) or len(records)==cfg['discovery_episodes']
    return panel,records,done


def discovery_chunk(work,plan):
    with lock(work,'discover'):
        if (work/'discovery').exists():
            authenticated_packet(work/'discovery',[sha(work/'plan.json')])
            return
        panel,records,done=discovery_state(work,plan)
        cfg=plan['config']
        ref=Path(plan['reference'])/'matched_starts.pt'
        if sha(ref)!=plan['reference_starts_sha256']:
            raise ValueError('Sibling matched starts changed')
        anchors=torch.load(ref,weights_only=True,map_location='cpu')
        def callback(api,adapter,d):
            for idx in range(len(records),min(len(records)+4,cfg['discovery_episodes'])):
                seed=cfg['discovery_seed']+idx
                attempt=note_attempt(work,'discovery',[seed],cfg['prefix_cap'])
                before=api['decisions']()
                positions=[a for group in anchors.values() for a in group if a['seed']==seed]
                adds,checked,steps=scan_seed(api,adapter,d,plan,panel,seed,positions)
                if api['decisions']()-before!=steps:
                    raise ValueError('Discovery decision accounting mismatch')
                finish_attempt(attempt,steps)
                with packet(work/'seeds'/str(seed)) as tmp:
                    torch.save(adds,tmp/'starts.pt')
                    write(tmp/'receipt.json',dict(binding=[sha(work/'plan.json'),seed],files={'starts.pt':sha(tmp/'starts.pt')},
                          steps=steps,anchor_checks=checked,attempt=attempt.name))
                for source,start in adds.items():
                    panel[source].append(start)
                if all(len(v)==cfg['repeats'] for v in panel.values()):
                    break
        if not done:
            native(work,plan,callback)
        panel,records,done=discovery_state(work,plan)
        if done:
            with packet(work/'discovery') as tmp:
                torch.save(panel,tmp/'matched_starts.pt')
                write(tmp/'receipt.json',dict(binding=[sha(work/'plan.json')],files={'matched_starts.pt':sha(tmp/'matched_starts.pt')},
                    scanned_seed_receipt_sha256=[sha(work/'seeds'/str(cfg['discovery_seed']+i)/'receipt.json') for i in range(len(records))],
                    measured_unique_scan_decisions=sum(r['steps'] for r in records),physical_cost=cost_interval(work,'discovery'),
                    source_counts={s:len(v) for s,v in panel.items()},sibling_signature_checks=sum(len(r['anchor_checks']) for r in records)))


def missing_rows(key,goals):
    s,r,p,c=key
    return [dict(policy=p,source=s,repeat=r,command=c,target=g,commanded=c==g,issued=False,missing=True,
                 missing_reason='start_not_discovered',initially_at_target=g==s,initially_at_command=c==s,hit=False,censored=False)
            for g in goals]


def block_path(work,key):
    s,r,p,c=key
    return work/'commands'/f's{s}_r{r}_{p}_c{c}'


def command_slice(args,plan):
    work=args.work
    s,r,p=args.source,args.repeat,args.policy
    cs=args.commands; cfg=plan['config']; goals=plan['targets']
    if (s not in plan['sources'] or r not in range(cfg['repeats']) or len(cs)>8 or len(set(cs))!=len(cs)
            or not set(cs)<=set(goals)):
        raise ValueError('Invalid bounded source/repeat/command slice')
    authenticated_packet(work/'discovery',[sha(work/'plan.json')])
    discovery=sha(work/'discovery/receipt.json')
    starts=torch.load(work/'discovery/matched_starts.pt',weights_only=True,map_location='cpu')[s]
    start=starts[r] if r<len(starts) else None
    def callback(api,adapter,d):
        for c in cs:
            key=(s,r,p,c)
            path=block_path(work,key)
            binding=[discovery,*key]
            with lock(work,path.name):
                if path.exists():
                    authenticated_packet(path,binding)
                    continue
                maximum=len(start['prefix'])+cfg['horizon'] if start else 0
                attempt=note_attempt(work,'trial',list(key),maximum)
                before=api['decisions']() if api else 0
                rows=(d.execute_trial(api,adapter,policy=p,start=start,command=c,targets=goals,horizon=cfg['horizon'])
                      if start else missing_rows(key,goals))
                steps=api['decisions']()-before if api else 0
                if api:
                    gate_state(api,adapter,d,plan)
                own=next(row for row in rows if row['commanded'])
                if len(rows)!=len(goals) or steps!=(len(start['prefix'])+own['elapsed'] if start else 0):
                    raise ValueError('Incomplete command rows or decision accounting')
                finish_attempt(attempt,steps)
                with packet(path) as tmp:
                    with (tmp/'trials.jsonl').open('x') as stream:
                        for row in rows:
                            stream.write(json.dumps(row,allow_nan=False)+'\n')
                    write(tmp/'receipt.json',dict(binding=binding,files={'trials.jsonl':sha(tmp/'trials.jsonl')},
                                                 steps=steps,attempt=attempt.name))
    if all(block_path(work,(s,r,p,c)).exists() for c in cs):
        for c in cs:
            authenticated_packet(block_path(work,(s,r,p,c)),[discovery,s,r,p,c])
    elif start is None:
        callback(None,None,None)
    else:
        native(work,plan,callback)


def finalize(args,plan):
    from hpc_runs.first_hit_control.aggregate_evaluation import read_shard
    from hpc_runs.first_hit_control.dmlab_evaluate import summarize_rows
    from hpc_runs.first_hit_control.provenance import audit_source_snapshots
    from hpc_runs.first_hit_control.reused_control import certify_retained_starts
    work,s=args.work,args.source
    if s not in plan['sources']:
        raise ValueError('Undeclared source')
    ref=Path(plan['reference'])
    base=read_shard(ref)
    if base.receipt['summary_sha256']!=plan['reference_sha256']:
        raise ValueError('Reference changed')
    cfg=dict(plan['config'],focus_sources=[s])
    disc=authenticated_packet(work/'discovery',[sha(work/'plan.json')])
    disc_id=sha(work/'discovery/receipt.json')
    scan_panel,seed_receipts,done=discovery_state(work,plan)
    if not done or [sha(work/'seeds'/str(cfg['discovery_seed']+i)/'receipt.json') for i in range(len(seed_receipts))]!=disc['scanned_seed_receipt_sha256']:
        raise ValueError('Discovery freeze must bind its complete consecutive seed ledger')
    all_starts=torch.load(work/'discovery/matched_starts.pt',weights_only=True,map_location='cpu')
    panel={s:all_starts[s]}
    if len(panel[s])!=len(scan_panel[s]):
        raise ValueError('Sealed starts differ from the seed ledger')
    goals=plan['targets']
    baseline_rows=[]; block_hashes={}; decisions=0
    if args.output.exists():
        old=read_shard(args.output)
        provenance=read(args.output/'recovery_receipt.json')
        bound=old.summary['derived_from_command_recovery']['recovery_receipt_sha256']
        if (bound!=sha(args.output/'recovery_receipt.json') or old.identity!=base.identity
                or old.summary['source_panel']!=[s] or provenance['plan_sha256']!=sha(work/'plan.json')
                or provenance['discovery_receipt_sha256']!=disc_id or any(
                    sha(work/'commands'/key/'receipt.json')!=value for key,value in provenance['command_receipt_sha256'].items())):
            raise ValueError('Existing derived command recovery differs')
        return
    with packet(args.output) as temp:
        shutil.copytree(ref/'source_snapshot',temp/'source_snapshot')
        with (temp/'trials.jsonl').open('xb') as out:
            for repeat in range(cfg['repeats']):
                for policy in ('source','first_hit'):
                    for command in goals:
                        key=(s,repeat,policy,command)
                        path=block_path(work,key)
                        rec=authenticated_packet(path,[disc_id,*key])
                        block_hashes[path.name]=sha(path/'receipt.json')
                        decisions+=rec['steps']
                        with (path/'trials.jsonl').open('rb') as stream:
                            for line in stream:
                                out.write(line)
                                row=json.loads(line)
                                baseline_rows.append({k:v for k,v in row.items() if k!='trajectory'})
        torch.save(panel,temp/'matched_starts.pt')
        costs=dict(reference_discovery_decisions=plan['original_discovery_decisions'],
                   shared_scan_id=disc_id,shared_scan_decisions=disc['measured_unique_scan_decisions'],
                   shared_scan_physical=disc['physical_cost'],trial_decisions=decisions,
                   trial_physical=cost_interval(work,'trial',s))
        recovery=dict(schema='intrmotiv/exact-command-block-recovery/v1',source=s,work=str(work),
                      plan_sha256=sha(work/'plan.json'),adapter_sha256=plan['adapter_sha256'],
                      discovery_receipt_sha256=disc_id,command_receipt_sha256=block_hashes,costs=costs,
                      reference_receipt=base.receipt,physical_scope='Recovery decisions only. Failed older jobs are excluded.')
        write(temp/'recovery_receipt.json',recovery)
        derived=dict(schema=recovery['schema'],recovery_receipt_sha256=sha(temp/'recovery_receipt.json'))
        manifest=dict(base.manifest,evaluation_config=cfg,derived_from_command_recovery=derived)
        write(temp/'pre_run_manifest.json',manifest)
        audit=audit_source_snapshots(temp/'source_snapshot')
        if not audit['current_sources_unchanged'] or not audit['archive_valid']:
            raise ValueError('Original source archive changed before publication')
        source_ok=sha(Path(plan['run_dir'])/'config.json')==manifest['original_config_sha256']
        checkpoint_ok=sha(Path(manifest['source_checkpoint']))==manifest['source_checkpoint_sha256']
        if not source_ok or not checkpoint_ok:
            raise ValueError('Original model/config changed before publication')
        logical=plan['original_discovery_decisions']+decisions
        summary=dict(base.summary,config=cfg,source_panel=[s],decisions=logical,
                     derived_from_command_recovery=derived,source_audit=audit,checkpoint_unchanged=checkpoint_ok,
                     source_configuration_unchanged=source_ok,matched_starts_sha256=sha(temp/'matched_starts.pt'),
                     trials_sha256=sha(temp/'trials.jsonl'),
                     missing=[dict(source=s,repeat=i,reason='start_not_discovered') for i in range(len(panel[s]),cfg['repeats'])],
                     outcomes=summarize_rows(baseline_rows,goal_vocabulary=goals,declared_starts=[(s,r) for r in range(cfg['repeats'])],
                                             observed_targets=goals))
        write(temp/'summary.json',summary)
        validated=read_shard(temp)
        _,_,checked=certify_retained_starts(validated,panel)
        _,_,ledger_starts=certify_retained_starts(validated,{s:scan_panel[s]})
        if checked!=ledger_starts or validated.identity!=base.identity or logical>plan['original_guard']:
            raise ValueError('Published source semantics differ from the frozen reference')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    phases=parser.add_subparsers(dest='phase',required=True)
    setup=phases.add_parser('prepare')
    setup.add_argument('--reference',type=Path,required=True)
    setup.add_argument('--reference-sha256',required=True)
    setup.add_argument('--run-dir',type=Path,required=True)
    setup.add_argument('--sources',type=int,nargs='+',required=True)
    discover=phases.add_parser('discover')
    chunk=phases.add_parser('discovery-chunk')
    command=phases.add_parser('commands')
    command.add_argument('--repeat',type=int,required=True)
    command.add_argument('--policy',choices=['source','first_hit'],required=True)
    command.add_argument('--commands',nargs='+',type=int,required=True)
    out=phases.add_parser('finalize')
    out.add_argument('--output',type=Path,required=True)
    for sub in (setup,discover,chunk,command,out):
        sub.add_argument('--work',required=True,type=Path)
    for sub in (command,out):
        sub.add_argument('--source',type=int,required=True)
    args=parser.parse_args()
    args.work=args.work.resolve()
    if args.phase=='prepare':
        prepare(args)
        return
    plan=checked_plan(args.work)
    if args.phase=='discover':
        while not (args.work/'discovery').exists():
            subprocess.run([sys.executable,str(Path(__file__).resolve()),'discovery-chunk','--work',str(args.work)],check=True)
        authenticated_packet(args.work/'discovery',[sha(args.work/'plan.json')])
    elif args.phase=='discovery-chunk':
        discovery_chunk(args.work,plan)
    elif args.phase=='commands':
        command_slice(args,plan)
    else:
        args.output=args.output.resolve()
        finalize(args,plan)


if __name__=='__main__':
    main()
