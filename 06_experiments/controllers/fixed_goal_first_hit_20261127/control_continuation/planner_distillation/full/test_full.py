from copy import deepcopy
from itertools import product
from unittest.mock import patch
import json
import sys

import pytest

import contract
import schedule
import score_full


def pilot():
    return dict(qualified=True,student_positive_matched_mean=True,weights_sha256=contract.WEIGHTS,new_commands=32,
                output=dict(histories=[[0,0],[8,0]],blind=dict(complete=True,same_actions=True,same_pose_and_dg=True),
                            policies=dict(blind=dict(first_bounds=[0.,0.]),planned=dict(first_bounds=[.9,.9]),
                                          distilled=dict(requests=30,issued=30,first_bounds=[.01,.01]))))


def test_own_gate_and_full_manifest():
    assert contract.valid_gate(pilot())
    for target, key, value in [((), "student_positive_matched_mean",False),((),"qualified",False),
                               ((),"weights_sha256","wrong"),(("output","blind"),"same_pose_and_dg",False),
                               (("output","policies","distilled"),"first_bounds",[0,.9]),
                               (("output","policies","distilled"),"issued",29)]:
        rec=pilot()
        inner=rec
        for item in target:
            inner=inner[item]
        inner[key]=value
        assert not contract.valid_gate(rec)
    m=schedule.manifest()
    assert m==json.loads((contract.HERE/"manifest.json").read_text())
    new={(v["cohort"],v["source"],r,g) for v in m["tasks"] if v["kind"]=="run" for r in v["repeats"] for g in contract.GOALS}
    reused={("fresh",s,r,g) for s,r in contract.PILOT_STARTS for g in contract.GOALS}
    assert len(new)==1504 and len(reused)==32 and not new.intersection(reused)
    assert len(new|reused)==1536 and len(m["tasks"])==34
    for v in m["tasks"]:
        if v["kind"]=="score":
            assert len(v["depends"])==16 and {name.split("_")[0] for name in v["depends"]}=={v["cohort"]}
    assert all(k in v["reviewed_sbatch"] for v in m["tasks"] for k in ("--partition=cpu","--mem=32G"))


def test_independent_units_and_restricted_time_identification():
    histories=[(0,0),(8,0),(1,0),(1,1),(2,1),(3,1)]
    seeds={(0,0):100,(8,0):101,(1,0):101,(1,1):150,(2,1):150}
    p=contract.panels_for("fresh",histories,seeds)
    assert p["seed_disjoint"]==[(1,1),(2,1)] and len(p["nonpilot"])==4
    ix={("distilled",s,r,g,g):dict(issued=True) for s,r in p["seed_disjoint"] for g in contract.GOALS}
    support=contract.independent_support(p["seed_disjoint"],seeds,ix)
    assert not support["all_targets_have_multiple_independent_seeds"] and len(support["one_independent_seed"])==16
    assert contract.independent_support([],seeds,{})["zero_independent_seeds"]==list(range(16))
    rows=[dict(issued=False),dict(issued=True,hit=True,hit_time=5,censored=False),
          dict(issued=True,hit=False,censored=True,elapsed=4),dict(issued=True,hit=False,censored=False,elapsed=256)]
    out=score_full.timing([(s,0) for s in range(4)],{("distilled",s,0,8,8):x for s,x in enumerate(rows)},8)
    assert out["mean_restricted_time_bounds"]==[(1+5+4+256)/4,(256+5+256+256)/4]
    assert all(n==1 for n in out["outcomes"].values())


def test_packet_dispatch_and_prevent_pilot_reissue(tmp_path,monkeypatch):
    import worker
    monkeypatch.setattr(worker,"TABLE",tmp_path)
    calls=[]
    monkeypatch.setattr(worker.subprocess,"run",lambda cmd,check: calls.append(cmd))
    worker.execute("fresh",8)
    assert sum("--blind" in c for c in calls)==4
    assert sum("--blind" not in c for c in calls)==4
    assert {c[c.index("--repeat")+1] for c in calls}=={"1","2"}
    for c in range(8):
        folder=tmp_path/f"packets/fresh/s8_r1/blind/{c}"
        folder.mkdir(parents=True)
        (folder/"receipt.json").write_text("{}")
    calls.clear()
    worker.execute("fresh",8)
    assert sum("--blind" in c for c in calls)==3
    assert sum("--blind" not in c for c in calls)==4


def test_no_submit_when_own_gate_unavailable(tmp_path,monkeypatch):
    monkeypatch.setattr(schedule,"FULL",tmp_path)
    (tmp_path/"manifest.json").write_text(json.dumps(schedule.manifest()))
    monkeypatch.setattr(schedule,"check_gate",lambda **kw: (_ for _ in ()).throw(ValueError("missing student pilot")))
    with patch("subprocess.check_output") as sbatch,pytest.raises(ValueError,match="student pilot"):
        schedule.submit()
    sbatch.assert_not_called()


def test_complete_native_scorer_fresh_panel_retains_seed_overlap(tmp_path, monkeypatch):
    """Integration fixture for the full 768-command cohort and both packet namespaces."""
    from pathlib import Path
    import hashlib
    import physical

    # Keep the pilot, fresh worker and original table in physically distinct roots.
    full, table, pilot = [tmp_path/n for n in ("full","table","pilot")]
    for folder in (full,table,pilot):
        folder.mkdir()
    table_data=b"original table"
    student_data=b"fixture student"
    table_weights=hashlib.sha256(table_data).hexdigest()
    student_weights=hashlib.sha256(student_data).hexdigest()
    (table/"policy.npz").write_bytes(table_data)
    (pilot/"decoder_and_final_layer.pt").write_bytes(student_data)
    (table/"starts").mkdir()
    start_file=table/"starts/receipt.json"
    start_file.write_text("{}")
    digest=contract.digest(start_file)
    (table/"report.json").write_text('{"checkpoint_sha256":"unit-test"}')
    (full/"gate.json").write_text("{}")
    audit=tmp_path/"full_analysis_recovery_release_20261130"
    audit.mkdir()
    (audit/"field_reuse_audit.json").write_text('{"artifacts":{"common_panel_fields":{"path":"/test/atlas"}}}')
    for s,r in product(range(16),range(3)):
        # Both pilot starts and all other repeat-0 histories use seed A.
        # Every remaining repeat is independent of screening, with two seed clusters.
        seed=100+r
        for policy in ("blind","distilled"):
            root=(table if policy=="blind" else pilot if contract.imported_pilot("fresh",s,r) else full)
            weight=table_weights if policy=="blind" else student_weights
            for c in range(16):
                order=[s]+[g for g in contract.GOALS if g!=s]
                visited=order[:order.index(c)+1] if policy=="blind" else [s]+([c] if c!=s else [])
                n=len(visited)-1
                rows=[]
                for g in contract.GOALS:
                    row=dict(policy=policy,source=s,repeat=r,cohort="fresh",command=c,target=g,commanded=c==g,
                             initially_at_target=g==s,initially_at_command=c==s,issued=True,exact_start_verified=True,
                             prefix_seed=seed,hit=g in visited,hit_time=visited.index(g) if g in visited else None,
                             elapsed=n,censored=False,successor_unknown=False)
                    if g==c:
                        row.update(trajectory=[dict(elapsed=i,position=[i,0],rotation=[0],dg=[v],winner=[v])
                                               for i,v in enumerate(visited)],executed_actions=[0]*n)
                    rows.append(row)
                dst=root/"packets/fresh"/f"s{s}_r{r}"/policy/str(c)
                dst.mkdir(parents=True)
                path=dst/"trials.jsonl"
                path.write_text("\n".join(map(json.dumps,rows)))
                (dst/"receipt.json").write_text(json.dumps(dict(binding=[digest,weight,"fresh",s,r,policy,c],
                                                              files={"trials.jsonl":contract.digest(path)})))
    for module in (score_full,contract):
        monkeypatch.setattr(module,"TABLE",table)
        monkeypatch.setattr(module,"FULL",full)
        monkeypatch.setattr(module,"PILOT",pilot)
    monkeypatch.setattr(score_full,"BASE",tmp_path)
    monkeypatch.setattr(score_full,"check_gate",lambda:{})
    # Resolve the already tested canonical v2 reader/estimator, then switch input roots.
    native=Path(__file__).resolve().parents[2]/"native"
    if not (native/"metrics_v2.py").is_file():
        native=contract.V2
    monkeypatch.syspath_prepend(str(native))
    if native==contract.V2:
        monkeypatch.syspath_prepend(str(contract.BASE/"action_model_native_20261130_r1"))
    if "metrics_v2" not in sys.modules:
        monkeypatch.delitem(sys.modules,"worker",raising=False)
        monkeypatch.delitem(sys.modules,"metrics",raising=False)
    monkeypatch.setattr(score_full,"V2",native)
    # The separate physical tests execute the real atlas scorer; here ensure it receives
    # exactly the authenticated student own-command paths, including pilot imports.
    def physical_fixture(rows, scope, panels, *_):
        return dict(commands=len(rows),independent_histories=len(panels["seed_disjoint"]),cohort=scope)
    monkeypatch.setattr(physical,"analyze_student",physical_fixture)
    result=score_full.analyze("fresh")
    assert result["optional_controls"]["planned"]["available_commands"]==0
    assert result["physical"]==dict(commands=768,independent_histories=32,cohort="fresh")
    assert result["goal_control"]["all"]["student_time"]["requests"]==720
    assert result["goal_control"]["all"]["complete_blind_zero_first"]
    assert result["goal_control"]["nonpilot"]["student_time"]["requests"]==690
    assert result["goal_control"]["seed_disjoint"]["student_time"]["requests"]==480
    assert result["independent_support"]["all_targets_have_multiple_independent_seeds"]
    assert result["independent_support"]["by_goal"][0]["decision_seeds"]==[101,102]


def test_conditional_job_records_nonpositive_pilot_without_any_full_submission(tmp_path,monkeypatch):
    import registration
    report=pilot()
    report["student_positive_matched_mean"]=False
    report["output"]["policies"]["distilled"]["first_bounds"]=[-.1,-.1]
    assert contract.pilot_outcome(report)=="qualified_nonpositive"
    monkeypatch.setattr(registration,"FULL",tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID","2000")
    monkeypatch.setattr(registration,"evidence",lambda **kw:(contract.pilot_outcome(report),{"fixture":True}))
    with patch.object(registration.schedule,"submit") as invoke:
        result=registration.decide()
    assert result["outcome"]=="qualified_nonpositive" and result["expand"] is False
    assert json.loads((tmp_path/"student_expansion_decision.json").read_text())==result
    invoke.assert_not_called()
    with patch.object(registration.schedule,"submit") as invoke:
        monkeypatch.setattr(registration,"FULL",tmp_path/"new")
        registration.FULL.mkdir()
        monkeypatch.setattr(registration,"evidence",lambda **kw:("expand",{"fixture":True}))
        assert registration.decide()["expand"]
        invoke.assert_called_once()


def test_registers_exactly_one_dispatcher_after_student_score(tmp_path,monkeypatch):
    import registration
    from types import SimpleNamespace
    parent=tmp_path/"student-pilot"
    (parent/"submitted").mkdir(parents=True)
    (parent/"submitted/score").write_text("817")
    monkeypatch.setattr(registration,"FULL",tmp_path)
    monkeypatch.setattr(registration,"PILOT",parent)
    monkeypatch.setattr(registration,"check_sources",lambda:None)
    monkeypatch.setattr(registration,"imported",lambda *a:SimpleNamespace(status=lambda j:("PENDING","0:0")))
    with patch.object(registration.subprocess,"check_output",return_value="821\n") as sb:
        rec=registration.register()
        assert registration.register()==rec
    assert rec["dispatcher_job"]=="821" and "--dependency=afterok:817" in rec["command"]
    assert rec["command"][-1]=="decide" and sb.call_count==1
