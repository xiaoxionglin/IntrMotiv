"""Score independent-reset native paths against the frozen common-trajectory atlas."""
from pathlib import Path
import importlib.util
import json

HERE=Path(__file__).resolve().parent
BASE=HERE.parent


def run():
    spec=importlib.util.spec_from_file_location("matched_fields",BASE/"action_model_distilled_full_20261130_r1/physical.py")
    fields=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fields)
    score=fields.score
    audit=BASE/"full_analysis_recovery_release_20261130/field_reuse_audit.json"
    atlas_file=Path(score.read(audit)["artifacts"]["common_panel_fields"]["path"])
    atlas=score.Atlas(score.load_field(audit,atlas_file,16))
    distances=score.FootprintDistances(atlas)
    result={}
    for policy in ("planned","blind"):
        paths={}
        for block in range(64):
            source=block%16
            folder=HERE/f"block_{block:02}"
            binding=[score.file_hash(folder/"starts/receipt.json"), score.file_hash(folder/"policy.npz")]
            paths[source,block//16]={}
            for g in range(16):
                row,_=score.read_command(folder,binding,("fresh",source,0,policy,g))
                paths[source,block//16][g]=score.compact_path(row,atlas,distances)
        result[policy]=fields.panel_result(sorted(paths),paths)
    return dict(atlas_sha256=score.file_hash(atlas_file),policies=result)
if __name__=="__main__":
    print(json.dumps(run(),allow_nan=False))
