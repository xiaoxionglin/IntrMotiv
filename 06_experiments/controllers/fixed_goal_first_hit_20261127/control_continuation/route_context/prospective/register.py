"""Submit prospective command trials only, followed by their complete physical audit."""

import argparse
from contextlib import nullcontext
import fcntl
import json
from pathlib import Path

from start_register import SEEDS


HERE = Path(__file__).resolve().parent
PRIMARY = ("ordered", "blind")
SECONDARY = ("context", "contextblind")


def modes(root):
    selected = tuple(json.loads((root / "panel.json").read_bytes())["modes"])
    if selected not in (PRIMARY, PRIMARY + SECONDARY):
        raise ValueError("Run both matched controllers for each enabled comparison")
    return selected


def tasks(root):
    selected = modes(root)
    pilot = "ordered_0_0"
    queries = []
    for mode in selected:
        for block in range(2 * len(SEEDS)):
            seed = SEEDS[block % len(SEEDS)]
            for first in (0, 8):
                name = f"{mode}_{block}_{first}"
                parents = [f"start_{seed}"] if name == pilot else [f"start_{seed}", pilot]
                yield name, "run.sh", [mode, block, *range(first, first + 8)], parents
                queries.append(name)
    yield "physical", "physical.sh", [], queries


def start_dependencies(root, live):
    """Use a Slurm dependency until the signed reset and interior packets are available.

    Persist this scheduler decision so a retry renders the same command after starts finish.
    Completed starts are independently authenticated at trial execution and physical audit.
    """
    path = root / "jobs/acquisition.json"
    saved = json.loads(path.read_bytes()) if path.exists() else None
    plan = {}
    for i, seed in enumerate(SEEDS):
        name = f"start_{seed}"
        receipt = root / "start_jobs" / f"{seed}.json"
        if receipt.exists():
            rec = json.loads(receipt.read_bytes())
            if rec["command"][-2:] != [str(root / "start.sh"), str(seed)] or not rec["job"].isdigit():
                raise ValueError(f"Invalid acquisition registration for seed {seed}")
            job = rec["job"]
        elif live or saved is not None:
            raise ValueError(f"Missing acquisition registration for seed {seed}")
        else:
            job = name
        if saved is not None:
            if saved[name]["job"] != job:
                raise ValueError(f"Acquisition registration changed for seed {seed}")
            plan[name] = saved[name]
        else:
            published = all((root / f"block_{b:02}/starts/receipt.json").is_file()
                            for b in (i, i + len(SEEDS)))
            plan[name] = dict(job=job, wait=not published)
    if len({v["job"] for v in plan.values()}) != len(SEEDS):
        raise ValueError("Repeated acquisition job ID")
    if live and saved is None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(plan, indent=2) + "\n")
        tmp.replace(path)
    return {k: v["job"] if v["wait"] else None for k, v in plan.items()}


def register(root, live):
    root = Path(root).resolve()
    if live:
        from start_register import submit_once
        (root / "jobs").mkdir(exist_ok=True)
        (root / "slurm").mkdir(exist_ok=True)
    guard = (root / "jobs/registration.lock").open("a") if live else nullcontext()
    with guard as lock:
        if live:
            fcntl.flock(lock, fcntl.LOCK_EX)
        ids = start_dependencies(root, live)
        for name, script, arguments, parents in tasks(root):
            deps = [ids[n] for n in parents if ids[n] is not None]
            command = ["sbatch", "--parsable", "--partition=cpu", "--constraint=milan", "--exclude=n3507",
                       "--ntasks=1", "--cpus-per-task=2", "--mem=12G", "--time=01:00:00",
                       f"--chdir={root}", f"--output={root}/slurm/%j.out", f"--error={root}/slurm/%j.err",
                       f"--job-name=dg_next_{name}"]
            if deps:
                command += ["--dependency=afterok:" + ":".join(deps), "--kill-on-invalid-dep=yes"]
            command += [str(root / script), *map(str, arguments)]
            if live:
                ids[name] = submit_once(root / "jobs" / f"{name}.json", command)
                print(name, ids[name], flush=True)
            else:
                ids[name] = name
                print(json.dumps(command))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    register(HERE, parser.parse_args().submit)
