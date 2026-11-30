"""Complete the stationary student readout's fit-era certificate API in its isolated user site."""
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys


BASE = Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127")
SOURCE = BASE.parents[3] / "source_first_hit_control_20261127_r3"
ORIGINAL = "5d7d91b767b30a1e00f4fd461277dc53d40cb92b4096371de935ca2bdeee8a90"
QUALIFIED = "fdd297a62f6b40194d1d81686427e40db0afdeb14be7a0cde5044c117e4aa51d"
REL = Path("hpc_runs/first_hit_control/eligibility.py")
WORKERS = {BASE / folder / "worker.py" for folder in (
    "action_model_distilled_native_20261130_r1", "action_model_distilled_full_20261130_r1")}
WORKERS.add(BASE / "native_student_certificate_20261130_r1/qualify.py")


def install():
    from hpc_runs.first_hit_control import eligibility

    old_path = Path(eligibility.__file__).resolve()
    qualified_path = BASE / "full_analysis_recovery_release_20261130" / REL
    if (old_path != SOURCE / REL or hashlib.sha256(old_path.read_bytes()).hexdigest() != ORIGINAL or
            hashlib.sha256(qualified_path.read_bytes()).hexdigest() != QUALIFIED):
        raise ValueError("Student certificate helper or anchored native source differs")
    spec = spec_from_file_location("_c05_fitting_certificate", qualified_path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    # The environment retains its native certification function. The student calls this additional stored-fit validator.
    eligibility.validate_legacy_certificate = module.validate_legacy_certificate


if sys.argv and Path(sys.argv[0]).resolve() in WORKERS:
    install()
