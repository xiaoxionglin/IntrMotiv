"""Recovery permits only bound artifacts, known receipts and one authentication on a live link."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import recover_releases as recovery


class Recovery(unittest.TestCase):
    def test_traversal_and_duplicate_member_rejected(self):
        for names in (("../escape",), ("safe","safe")):
            data=io.BytesIO()
            with tarfile.open(fileobj=data,mode="w") as tar:
                for name in names:
                    tar.addfile(tarfile.TarInfo(name),io.BytesIO())
            with self.assertRaises(ValueError):
                recovery.files(data.getvalue())

    def test_provenance_checked_before_mutation(self):
        content=b"payload"
        manifest=(hashlib.sha256(content).hexdigest()+"  clean\n").encode()
        raw=recovery.archive({"files.sha256":manifest,"clean":content})
        entry=("example.tar",recovery.sha(raw),recovery.sha(manifest))
        with patch.dict(recovery.PACKAGES,{"sample":entry}):
            self.assertEqual(recovery.checked_bundle("sample",raw)["clean"][0],content)
            with self.assertRaises(ValueError):
                recovery.checked_bundle("sample",raw+b"changed")

    def test_ambiguous_registration_blocks_resubmission_even_if_queue_history_is_empty(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            self.assertFalse(recovery.registry_guard(root,recovery.STUDENT,[]))
            (root/"desktop_registration_attempt.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"Reconcile"):
                recovery.registry_guard(root,recovery.STUDENT,[])
            (root/"submitted").mkdir()
            for i,name in enumerate(recovery.RECEIPTS[recovery.STUDENT]):
                (root/name).write_text(str(i+100))
            self.assertTrue(recovery.registry_guard(root,recovery.STUDENT,["100","101","102"]))
            with self.assertRaisesRegex(ValueError,"without a release receipt"):
                recovery.registry_guard(root,recovery.STUDENT,["103"])

    def test_interrupted_optional_download_retains_the_original_accounting_and_new_ids(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            before={"stage":"original_accounting","original_sacct":"8967780|COMPLETED|0:0"}
            after=dict(before,stage="registrations_complete",registrations={"student":{"score":"123"}},errors={})
            header=b"".join(b"RECEIPT "+json.dumps(row).encode()+b"\n" for row in (before,after))
            score,warning=recovery.store_wire(header+b"ARTIFACTS 100 checksum\nincomplete",root)
            self.assertEqual(score,after)
            self.assertTrue(warning)
            self.assertEqual([json.loads(line) for line in (root/"remote_receipts.jsonl").read_text().splitlines()],[before,after])
            payload=recovery.archive({"sample.json":b"checks"},compress=True)
            prefix=f"ARTIFACTS {len(payload)} {recovery.sha(payload)}\n".encode()
            score,warning=recovery.store_wire(header+prefix+payload,root)
            self.assertIsNone(warning)
            self.assertEqual(next(root.glob("result_*/sample.json")).read_bytes(),b"checks")

    def test_auth_failure_stops_after_one_attempt(self):
        with TemporaryDirectory() as folder:
            root=Path(folder); output=root/"result"; (root/"inputs.tar").write_bytes(b"test")
            sock=MagicMock()
            sock.__enter__.return_value.recv.return_value=b"SSH-2.0-fixture"
            with (patch.dict(recovery.PACKAGES,{"example":("inputs.tar","hash","manifest")},clear=True),
                  patch.object(recovery,"checked_bundle"), patch.object(recovery.socket,"create_connection",return_value=sock),
                  patch.object(recovery.subprocess,"run",return_value=subprocess.CompletedProcess([],255,b"",b"Permission denied")) as ssh):
                self.assertEqual(recovery.desktop(1,root,output),2)
                ssh.assert_called_once()
                self.assertIn("BatchMode=yes",ssh.call_args.args[0])
                record=json.loads((output/"monitor.jsonl").read_text().splitlines()[-1])
                self.assertEqual(record["state"],"stopped_after_single_ssh")


if __name__=="__main__":
    unittest.main()
