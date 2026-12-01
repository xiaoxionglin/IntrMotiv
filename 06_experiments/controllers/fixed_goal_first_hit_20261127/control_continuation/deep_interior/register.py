"""Register the two fixed discovery origins, matched queries and atlas audit once."""
import argparse
from contextlib import nullcontext
import fcntl
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
BLOCKS = (34, 42)
MODES = ("aware", "blind")


def tasks():
    """Yield stable job names, script arguments and prerequisite job names."""
    collection = []
    for block in BLOCKS:
        for index in range(1, 7):
            name = f"collect_{block}_{index}"
            yield name, "run.sh", ["collect", block, index], collection[:1]
            collection.append(name)
    trial_pilot = "aware_34_4"
    yield trial_pilot, "run.sh", ["act", 34, "aware", 4], collection
    queries = [trial_pilot]
    for block in BLOCKS:
        for mode in MODES:
            goals = [g for g in range(16) if (block, mode, g) != (34, "aware", 4)]
            for first in range(0, len(goals), 4):
                group = goals[first:first + 4]
                name = f"{mode}_{block}_goals_{group[0]}"
                yield name, "run.sh", ["act", block, mode, *group], [trial_pilot]
                queries.append(name)
    yield "physical", "physical.sh", [], queries


def register(root, live):
    if live:
        (root / "slurm").mkdir(exist_ok=True)
        (root / "jobs").mkdir(exist_ok=True)
    lock = (root / "jobs/registration.lock").open("a") if live else nullcontext()
    with lock as guard:
        if live:
            fcntl.flock(guard, fcntl.LOCK_EX)
        ids = {}
        for name, script, arguments, parents in tasks():
            command = ["sbatch", "--parsable", "--partition=cpu", "--constraint=milan", "--exclude=n3507",
                       "--ntasks=1", "--cpus-per-task=2", "--mem=12G", "--time=01:00:00",
                       f"--chdir={root}", f"--output={root}/slurm/%j.out", f"--error={root}/slurm/%j.err",
                       f"--job-name=dg_deep_{name}"]
            if parents:
                command.extend(["--dependency=afterok:" + ":".join(ids[p] for p in parents),
                                "--kill-on-invalid-dep=yes"])
            command.extend([str(root / script), *map(str, arguments)])
            if not live:
                print(json.dumps(command))
                ids[name] = name
                continue
            receipt = root / "jobs" / (name + ".json")
            if not receipt.exists():
                job = subprocess.check_output(command, text=True).strip().split(";")[0]
                if not job.isdigit():
                    raise ValueError(f"Unrecognized Slurm job ID for {name}: {job!r}")
                temporary = receipt.with_suffix(".tmp")
                temporary.write_text(json.dumps(dict(command=command, job=job)) + "\n")
                temporary.replace(receipt)
            saved = json.loads(receipt.read_bytes())
            if saved["command"] != command or not saved["job"].isdigit():
                raise ValueError(f"Registration differs for {name}")
            ids[name] = saved["job"]
            print(name, ids[name], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    register(HERE, parser.parse_args().submit)
