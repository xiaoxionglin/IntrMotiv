"""Publish a mixed native and exact-block source union with measured recovery costs."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import tempfile

from hpc_runs.first_hit_control.aggregate_evaluation import file_hash, read_shard


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_original(path, expected_hash):
    if file_hash(path) != expected_hash:
        raise ValueError("Original verified merge implementation changed")
    spec = importlib.util.spec_from_file_location("validated_source_union_v1", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def execution_costs(logical, jobs):
    scans, scan_physical, original_discovery, receipts = {}, {}, {}, []
    trial_lower, trial_upper = 0, 0
    plan_scans = {}
    if not len(jobs) == len(logical["discovery_per_process"]) == len(logical["trial_decisions_per_process"]) == 4:
        raise ValueError("Require all four singleton execution receipts")
    for spec, ref_scan, trial in zip(jobs, logical["discovery_per_process"], logical["trial_decisions_per_process"]):
        src = spec["source"]
        directory = Path(spec["argv"][spec["argv"].index("--output") + 1])
        summary = read(directory / "summary.json")
        if spec["mode"] == "native":
            if file_hash(directory / "summary.json") != spec["summary_sha256"] or "derived_from_command_recovery" in summary:
                raise ValueError("Previously successful native source changed")
            original_discovery[str(src)] = ref_scan
            trial_lower += trial
            trial_upper += trial
            receipts.append(dict(source=src, mode="native", job_id=spec["job_id"],
                                 summary_sha256=spec["summary_sha256"]))
            continue
        if spec["mode"] != "command_blocks":
            raise ValueError("Unknown singleton execution mode")
        path = directory / "recovery_receipt.json"
        digest = file_hash(path)
        rec = read(path)
        launch_plan = Path(spec["recovery_launch"])
        plan = read(launch_plan)
        work = Path(plan["work"])
        if (file_hash(launch_plan) != spec["recovery_launch_sha256"] or plan["outputs"][str(src)] != str(directory)
                or rec["work"] != str(work) or rec["adapter_sha256"] != plan["local_files"]["adapter.py"]
                or rec["plan_sha256"] != file_hash(work/"plan.json")):
            raise ValueError("Singleton execution differs from the submitted native recovery release")
        if (rec["schema"] != "intrmotiv/exact-command-block-recovery/v1" or rec["source"] != src
                or summary["derived_from_command_recovery"]["recovery_receipt_sha256"] != digest):
            raise ValueError("Exact-block recovery provenance differs from singleton certificate")
        costs = rec["costs"]
        scan_id = costs["shared_scan_id"]
        scan_cost = costs["shared_scan_decisions"]
        if (rec["discovery_receipt_sha256"] != scan_id
                or plan_scans.setdefault(rec["plan_sha256"],scan_id) != scan_id):
            raise ValueError("Sources from the same recovery plan must share the frozen discovery receipt")
        if (not re.fullmatch(r"[0-9a-f]{64}", scan_id) or type(scan_cost) is not int or scan_cost < 0
                or costs["reference_discovery_decisions"] != ref_scan or costs["trial_decisions"] != trial
                or scans.setdefault(scan_id, scan_cost) != scan_cost):
            raise ValueError("Recovery cost differs from scans, restored prefixes or native trial rows")
        for name, minimum in (("shared_scan_physical",scan_cost), ("trial_physical",trial)):
            bound = costs[name]
            if (type(bound["lower"]) is not int or type(bound["upper"]) is not int
                    or not minimum <= bound["lower"] <= bound["upper"]):
                raise ValueError("Invalid journaled-attempt cost bounds")
        if scan_physical.setdefault(scan_id, costs["shared_scan_physical"]) != costs["shared_scan_physical"]:
            raise ValueError("Shared discovery attempt journals differ between source receipts")
        trial_lower += costs["trial_physical"]["lower"]
        trial_upper += costs["trial_physical"]["upper"]
        receipts.append(dict(source=src, mode="command_blocks", recovery_receipt=str(path),
                             recovery_receipt_sha256=digest, costs=costs))
    scan_lower = sum(original_discovery.values()) + sum(v["lower"] for v in scan_physical.values())
    scan_upper = sum(original_discovery.values()) + sum(v["upper"] for v in scan_physical.values())
    lower, upper = scan_lower + trial_lower, scan_upper + trial_upper
    return dict(logical_decisions=logical["logical_decisions"], original_cap=logical["original_cap"],
                logical_upper_bound=logical["logical_upper_bound"],
                physical_decisions=lower if lower == upper else None,
                physical_decisions_lower=lower, physical_decisions_upper=upper,
                physical_scan_decisions_bounds=[scan_lower,scan_upper], physical_trial_decisions_bounds=[trial_lower,trial_upper],
                original_discovery_by_native_source=original_discovery, shared_scans=scans,
                reference_discovery_per_singleton=logical["discovery_per_process"],
                trial_decisions_per_singleton=logical["trial_decisions_per_process"],
                scope="Includes journals of the command-block recovery and successful native singletons. Costs of earlier aborted native evaluations are unknown and excluded."), receipts


def merge(bundle_path, anchor_path, destination):
    bundle = read(bundle_path)
    if destination.exists() or destination.parent != Path(bundle["main_root"]):
        raise ValueError("Require a fresh native source union in the specified cohort directory")
    legacy = load_original(Path(bundle["legacy_merge_path"]), bundle["legacy_merge_sha256"])
    # The existing merger checks each native trial and start, and fixes the row order.
    # Use a unique unadvertised sibling because it requires the same parent as its inputs.
    with tempfile.TemporaryDirectory(prefix=".mixed-source-union-", dir=destination.parent) as temporary:
        work = Path(temporary)
        payload = destination.parent / (work.name + ".payload")
        try:
            legacy.merge(bundle_path, anchor_path, payload)
            prov_path = payload/"source_union.json"
            provenance = read(prov_path)
            costs, receipts = execution_costs(provenance["decisions"], bundle["jobs"])
            provenance.update(schema="intrmotiv/mixed-execution-source-union/v2",
                description="Four certified singleton results in original source order.",
                decisions=costs, execution_receipts=receipts, prior_aborted_jobs=bundle["prior_aborted_jobs"])
            write(prov_path, provenance)
            derived = dict(schema=provenance["schema"], source_union_sha256=file_hash(prov_path))
            for name in ("pre_run_manifest.json", "summary.json"):
                path = payload/name
                record = read(path)
                record["derived_from_completed_shards"] = derived
                if name == "summary.json":
                    for key in ("physical_decisions", "physical_decisions_lower", "physical_decisions_upper"):
                        record[key] = costs[key]
                write(path, record)
            checked = read_shard(payload)
            if checked.summary["decisions"] != costs["logical_decisions"] or checked.summary["source_panel"] != [12,13,14,15]:
                raise ValueError("New source union no longer validates as the original fourth shard")
            if destination.exists():
                raise FileExistsError(destination)
            os.rename(payload, destination)
        finally:
            if payload.exists():
                # Only this invocation's unique, unpublished build directory is removable.
                os.rename(payload, work/"unpublished")
    print(json.dumps(dict(output=str(destination), summary_sha256=file_hash(destination/"summary.json"), decisions=costs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "anchors", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    merge(args.bundle, args.anchors, args.destination)
