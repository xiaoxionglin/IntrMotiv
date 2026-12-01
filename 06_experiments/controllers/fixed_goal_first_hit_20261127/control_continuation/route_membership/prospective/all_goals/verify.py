"""Verify native member/blind command sweeps, including previously completed DG4 paths."""
import gzip
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from shared_verify import ATLAS_SHA, GOALS, HORIZON, SEEDS, digest, read, verified_panel

BLOCKS = range(16, 32)
MODES = ('member', 'blind')
PRIMARY = 'route_context_prospective_20261201_r1'
PRIMARY_PACKET = '7f49d2cba620b99ee62beb9d15340c169790051f4bbc1005997144024b4694f6'
DG4_ROOT = 'membership_prospective_dg4_20261201_r1'
DG4_PACKET = '34885bc241c8e4ddcba83fd0cd81abca00451189b02141af2ec70fd46638bdee'
DG4_RELEASE = '267511323c6575bc6331d6bea0c11c69411b22b3be08e40bcc89b30f59601933'
UNIFORM_PACKET = '98da1a1edee3b178e98663a4c4a887511c913041aff151158eb0cf4feba4a95e'


def load_packet(path, sha):
    if digest(path) != sha:
        raise ValueError(f'Archived packet differs: {path}')
    return json.loads(gzip.decompress(path.read_bytes())) if path.suffix=='.gz' else read(path)


def unique_index(rows, key):
    indexed = {key(r): r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError('Duplicate archived block/role/goal')
    return indexed


def job_accounting(root, tasks):
    jobs = {}
    assigned = []
    ids = set()
    for name, script, args, _ in tasks:
        if name == 'physical':
            continue
        mode, block, *goals = args
        assigned.extend((mode,block,g) for g in goals)
        path = root/'jobs'/f'{name}.json'
        row = read(path)
        tail = [str(root/script),*map(str,args)]
        job = str(row['job'])
        if (row['command'][-len(tail):] != tail or f'--chdir={root}' not in row['command']
                or not job.isdigit() or job in ids):
            raise ValueError(f'Invalid job registration {name}')
        ids.add(job)
        jobs[name] = dict(job=job,receipt_sha256=digest(path))
    expected = {(m,b,g) for m in MODES for b in BLOCKS for g in GOALS if g!=4}
    if set(assigned)!=expected or len(assigned)!=len(expected):
        raise ValueError('Registration does not partition the 480 new commands')
    for attempt in range(13):
        raw = subprocess.check_output(['sacct','-X','-n','-P','-j',','.join(sorted(ids)),
                                       '-o','JobIDRaw,State,ExitCode,Elapsed'],text=True).splitlines()
        if (len(raw)==len(ids) and {r.split('|')[0] for r in raw}==ids
                and all(r.split('|')[1:3]==['COMPLETED','0:0'] for r in raw)):
            return dict(jobs=jobs,sacct=raw)
        if attempt<12:
            time.sleep(5)
    raise ValueError(f'Incomplete rollout scheduler accounting: {raw}')


def validate_start(primary, prior, uniform, block, meta, start_sha):
    coverage = primary['coverage'][str(block)]
    key = ('seed','depth','source','attained','position','rotation','signature_sha256')
    if (not meta['attained'] or meta['source']==4 or meta['block']!=block or len(meta['planned_prefix'])!=16
            or (meta['seed'],meta['depth'])!=(SEEDS[block-16],16) or any(meta[k]!=coverage[k] for k in key)
            or any(meta[k]!=uniform[k] for k in ('seed','depth','source','attained','signature_sha256'))
            or any(meta[k]!=prior[k] for k in ('seed','source','signature_sha256','block'))
            or uniform['block']!=block or not start_sha==prior['start_receipt_sha256']==uniform['start_receipt_sha256']
            ==primary['receipts'][str(block)]['start']):
        raise ValueError(f'Original and archived native controls have different starts at {block}')


def verify_block(root, previous_root, release, start, start_sha, dg4_record, atlas):
    b = start['block']
    receipts, records = {}, []
    common_origin = None
    for mode in MODES:
        rows, hashes, origin = verified_panel(root,mode,b,start,release,start_sha,atlas,
                                              goal_sources={4:(previous_root,DG4_RELEASE)})
        expected = dg4_record['policies']['member' if mode=='member' else 'member_blind']
        archived = next(r for r in rows if r['command']==4)
        if (hashes[4] != expected['receipt_sha256'] or archived['times'][4] != expected['hit_time']
                or archived['elapsed'] != expected['elapsed'] or archived['censored'] != expected['censored']
                or archived['mapped_entry'] != expected['mapped_entry']
                or archived['unknown'] != expected['unsurveyed'] + expected['outside_atlas']
                or archived['feedback_stats'] != expected['feedback_stats']):
            raise ValueError(f'Archived DG4 receipt/score differs on {b}/{mode}')
        if common_origin is not None and common_origin!=origin:
            raise ValueError(f'Member and blind origins differ on block {b}')
        common_origin = origin
        receipts[mode] = hashes
        for row in rows:
            if row['start_depth']!=16:
                raise ValueError(f'Wrong command depth on {b}/{mode}')
            row['depth']=16
            records.append(row)
    return records, receipts


def summarize(records, primary_records, uniform_rows, draws=10000, random_seed=20261203):
    """Use canonical own-vs-rival ordering and uniform-study seed/time interval estimators."""
    from uniform_compare import intervals, metrics, summarize as summarize_draws

    indexed = unique_index(records,lambda r:(r['block'],r['policy'],r['command']))
    previous = unique_index([r for r in primary_records if r['block'] in BLOCKS],
                            lambda r:(r['block'],r['policy'],r['command']))
    uniform = unique_index([u for u in uniform_rows if u['block'] in BLOCKS],lambda u:u['block'])
    if (set(indexed)!={(b,m,g) for b in BLOCKS for m in MODES for g in GOALS}
            or set(previous)!={(b,m,g) for b in BLOCKS for m in ('ordered','blind') for g in GOALS}
            or set(uniform)!=set(BLOCKS)):
        raise ValueError('A matched native or control command is missing')
    names = (*MODES,'ordered','ordered_blind','uniform')
    # The singleton depth axis matches the already-published uniform comparison helper.
    shape=(len(SEEDS),1,len(GOALS))
    eligible=np.ones(shape,dtype=bool)
    values={name:np.zeros((*shape,6)) for name in names}
    for i,b in enumerate(BLOCKS):
        u=uniform[b]
        if not u['attained'] or u['seed']!=SEEDS[i] or u['depth']!=16:
            raise ValueError('Unmatched uniform seed or depth')
        source=u['source']
        if source in GOALS:
            eligible[i,0,source]=False
        for mode,bank,label in (('member',indexed,'member'),('blind',indexed,'blind'),
                                ('ordered',previous,'ordered'),('ordered_blind',previous,'blind')):
            rows=[bank[b,label,g] for g in GOALS]
            if any(not r['issued'] or (r['source'],r['seed'],r['depth'])!=(source,u['seed'],16) for r in rows):
                raise ValueError('Unmatched starts in paired comparison')
            for item in metrics(rows,HORIZON):
                g=item['goal']
                row=rows[g]
                values[mode][i,0,g]=intervals(row['times'][g],row['censored'],row['elapsed'],item['order'])
        for g,t in enumerate(u['first_winner']):
            values['uniform'][i,0,g]=intervals(t,u['physical_terminal'] and t is None,u['executed'],(0.,0.))
    for left,right in (('member','blind'),('member','ordered'),('member','uniform'),
                       ('blind','ordered_blind'),('blind','uniform'),('ordered','uniform')):
        values[f'{left}_minus_{right}']=values[left]-values[right][...,[1,0,3,2,5,4]]
    picks=np.random.default_rng(random_seed).multinomial(len(SEEDS),[1/len(SEEDS)]*len(SEEDS),size=draws)
    groups={}
    for goal in [None,*GOALS]:
        mask=eligible if goal is None else eligible & (np.arange(len(GOALS))==goal)
        key='all' if goal is None else str(goal)
        groups[key]={}
        for mode,data in values.items():
            estimates=summarize_draws(data,mask,picks)
            if mode in names:
                estimates['observed_hits']=int(round((data[...,0]*mask).sum()/100))
                estimates['unresolved']=int(round(((data[...,1]-data[...,0])*mask).sum()/100))
            groups[key][mode]=estimates
    return dict(by_goal=groups,bootstrap=dict(unit='whole reset seed',seeds=list(SEEDS),draws=draws,seed=random_seed),
                registered_per_policy=256,initially_satisfied=int((~eligible).sum()),
                issued_noninitial=int(eligible.sum()),registered_uniform_tapes=16)


def run(root):
    import register
    import starts
    from hpc_runs.first_hit_control.physical_crossings import Atlas
    from hpc_runs.first_hit_control.trace_analysis import load_field

    old=root.parent/PRIMARY
    original=load_packet(old/'native.complete.json.gz',PRIMARY_PACKET)
    earlier=root.parent/DG4_ROOT
    dg4=load_packet(earlier/'native.complete.json.gz',DG4_PACKET)
    uniform=load_packet(root.parent/'prospective_uniform_20261201_r1/uniform.complete.json',UNIFORM_PACKET)
    audit=root.parent/'full_analysis_recovery_release_20261130/field_reuse_audit.json'
    atlas_path=Path(read(audit)['artifacts']['common_panel_fields']['path'])
    if (digest(old/'release.sha256')!=original['release'] or digest(old/'starts.sha256')!=original['acquisition_release']
            or digest(earlier/'release.sha256')!=dg4['release'] or dg4['release']!=DG4_RELEASE
            or dg4['archived_packet_sha256']!=PRIMARY_PACKET or uniform['primary_packet_sha256']!=PRIMARY_PACKET
            or dg4['archived_release']!=original['release'] or uniform['acquisition_release_sha256']!=original['acquisition_release']
            or not digest(atlas_path)==ATLAS_SHA==dg4['atlas_sha256']==original['atlas_sha256']==uniform['atlas_sha256']
            or digest(audit)!=original['atlas_audit_sha256']):
        raise ValueError('Archived source, acquisition or atlas differs')
    atlas=Atlas(load_field(audit,atlas_path,16))
    release=digest(root/'release.sha256')
    prior=unique_index(dg4['records'],lambda r:r['block'])
    urows=unique_index(uniform['records'],lambda r:r['block'])
    if set(prior)!=set(BLOCKS) or set(urows)!=set(range(32)):
        raise ValueError('Archived control start panel differs')
    records,receipts,coverage=[],{},{}
    for b in BLOCKS:
        state,meta=starts.read_start(old,b)
        start_sha=digest(old/f'block_{b:02}/starts/receipt.json')
        if state is None:
            raise ValueError('Previously attained interior became unavailable')
        validate_start(original,prior[b],urows[b],b,meta,start_sha)
        panel,hashes=verify_block(root,earlier,release,meta,start_sha,prior[b],atlas)
        receipts[b]=dict(start=start_sha,trials=hashes)
        observed={g for row in panel for g,t in enumerate(row['times']) if t is not None}
        coverage[b]=dict(original['coverage'][str(b)],witnessed=sorted(observed),unassessed=sorted(set(GOALS)-observed))
        records.extend(panel)
    return dict(schema='intrmotiv/prospective-membership-all-interiors/v1',release=release,
                reused_goal=4,reused_native_commands=32,new_native_commands=480,
                archived_dg4_packet_sha256=DG4_PACKET,archived_dg4_release=DG4_RELEASE,
                primary_packet_sha256=PRIMARY_PACKET,uniform_packet_sha256=UNIFORM_PACKET,
                atlas_sha256=ATLAS_SHA,atlas_audit_sha256=digest(audit),acquisition_release=original['acquisition_release'],
                coverage=coverage,receipts=receipts,records=records,scores=summarize(records,original['records'],uniform['records']),
                accounting=job_accounting(root,register.tasks()))


if __name__=='__main__':
    print(json.dumps(run(Path(__file__).resolve().parent),separators=(',',':'),allow_nan=False))
