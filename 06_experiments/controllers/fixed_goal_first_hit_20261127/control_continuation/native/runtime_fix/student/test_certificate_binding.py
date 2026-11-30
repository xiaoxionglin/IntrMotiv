"""Only the fitting-era saved-checkpoint validator augments the original runtime."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hpc_runs.first_hit_control import eligibility
import usercustomize as binding


class CertificateBinding(unittest.TestCase):
    def test_exact_sources_accepted_and_original_runtime_function_preserved(self):
        with TemporaryDirectory() as folder, ExitStack() as stack:
            base=Path(folder)
            anchored=base/"native"/binding.REL
            qualified=base/"full_analysis_recovery_release_20261130"/binding.REL
            anchored.parent.mkdir(parents=True)
            qualified.parent.mkdir(parents=True)
            anchored.write_text("def certify_slice_only_relabel(): return 'native'\n")
            qualified.write_text("def validate_legacy_certificate(): return 'fit'\n")
            for attr,value in (("SOURCE",base/"native"),("BASE",base),
                    ("ORIGINAL",sha256(anchored.read_bytes()).hexdigest()),
                    ("QUALIFIED",sha256(qualified.read_bytes()).hexdigest())):
                stack.enter_context(patch.object(binding,attr,value))
            stack.enter_context(patch.object(eligibility,"__file__",str(anchored)))
            stack.enter_context(patch.object(eligibility,"validate_legacy_certificate",None,create=True))
            original_certification=eligibility.certify_slice_only_relabel
            binding.install()
            self.assertEqual(eligibility.validate_legacy_certificate(),"fit")
            self.assertIs(eligibility.certify_slice_only_relabel,original_certification)
            qualified.write_text("def validate_legacy_certificate(): return 'wrong'\n")
            with self.assertRaisesRegex(ValueError,"differs"):
                binding.install()
            anchored.write_text("unqualified")
            with self.assertRaisesRegex(ValueError,"differs"):
                binding.install()


if __name__=="__main__":
    unittest.main()
