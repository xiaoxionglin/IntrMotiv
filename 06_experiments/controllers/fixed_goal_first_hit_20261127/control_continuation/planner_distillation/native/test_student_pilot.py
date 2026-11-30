"""Assemble complete independent student packets with the previously sealed controls."""
import hashlib
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import score


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(release, start_digest, weights_digest, source, policy, command):
    order=[source]+[g for g in range(16) if g!=source]
    visited=order[:order.index(command)+1] if policy=="blind" else ([source] if source==command else [source,command])
    elapsed=len(visited)-1
    rows=[]
    for target in range(16):
        row=dict(policy=policy, source=source, repeat=0, command=command, target=target, cohort="fresh",
                 commanded=command==target, initially_at_command=source==command, initially_at_target=source==target,
                 issued=True, exact_start_verified=True, prefix_seed=51000+source, elapsed=elapsed, censored=False,
                 successor_unknown=False, hit=target in visited,
                 hit_time=visited.index(target) if target in visited else None)
        if target==command:
            row["trajectory"]=[dict(elapsed=i,position=[i,0],rotation=[0],dg=[g],winner=[g]) for i,g in enumerate(visited)]
            row["executed_actions"]=[0]*elapsed
        rows.append(row)
    dest=release/"packets/fresh"/f"s{source}_r0"/policy/str(command)
    dest.mkdir(parents=True)
    (dest/"trials.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    (dest/"receipt.json").write_text(json.dumps(dict(binding=[start_digest,weights_digest,"fresh",source,0,policy,command],
                                                      files={"trials.jsonl":digest(dest/"trials.jsonl")})))
    return dest


class TestStudentPilot(unittest.TestCase):
    def test_full_sealed_student_and_preexisting_blind(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            student,teacher,analysis=[root/x for x in ("student","teacher","analysis")]
            for release in (student,teacher,analysis):
                release.mkdir()
                (release/"immutable").write_text("frozen")
                (release/"files.sha256").write_text(digest(release/"immutable")+"  immutable\n")
            original=Path(__file__).resolve().parents[2]/"native"
            for name in ("metrics_v2.py","metrics.py","worker.py"):
                source=original/name
                if not source.is_file():
                    source=(score.V2 if name=="metrics_v2.py" else score.TABLE)/name
                (analysis/name).symlink_to(source)
            (teacher/"starts").mkdir()
            (teacher/"starts/receipt.json").write_text("{}")
            (teacher/"policy.npz").write_bytes(b"teacher")
            (student/"decoder_and_final_layer.pt").write_bytes(b"student")
            for source,policy,command in product((0,8),("one_step","planned","blind","distilled"),range(16)):
                is_student=policy=="distilled"
                weights=student/"decoder_and_final_layer.pt" if is_student else teacher/"policy.npz"
                record(student if is_student else teacher,digest(teacher/"starts/receipt.json"),digest(weights),source,policy,command)
            with patch.multiple(score,HERE=student,TABLE=teacher,V2=analysis):
                score.run()
                r=json.loads((student/"student_pilot.json").read_text())
                self.assertTrue(r["qualified"])
                self.assertTrue(r["student_positive_matched_mean"])
                self.assertEqual(r["output"]["policies"]["distilled"]["requests"],30)
                self.assertEqual(r["output"]["policies"]["distilled"]["first_bounds"],[1.,1.])
                self.assertEqual(r["output"]["policies"]["blind"]["first_bounds"],[0.,0.])
                changed=student/"packets/fresh/s0_r0/distilled/1/trials.jsonl"
                changed.write_bytes(changed.read_bytes()+b" ")
                with self.assertRaisesRegex(ValueError,"packet binding"):
                    score.run()


if __name__=="__main__":
    unittest.main()
