"""Recover one NEMO login window. Reconcile original jobs, then register frozen releases."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import socket
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import time

HOSTS = ("nemo2-login.nemo.uni-freiburg.de", "login1.nemo.uni-freiburg.de", "login2.nemo.uni-freiburg.de")
BASE = Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127")
PYTHON = "/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python"
TABLE = "action_model_native_20261130_r1"
SCORER = "action_model_score_20261130_v2"
ORIGINAL = ("8967780", "8967781", "8967782", "8967822")
STUDENT = "action_model_distilled_native_20261130_r1"
DISPATCH = "action_model_distilled_full_20261130_r1"
PHYSICAL = "action_model_physical_20261130_r1"
# Local archive basename, archive SHA-256, installed manifest SHA-256.
PACKAGES = {
    STUDENT: ("intrmotiv-distilled-native-20261130.tar", "d32aeb6a14538479ac96ea732958405bd18cf79ed31814423392ae4967c89254",
              "242cd41bddb04d8aff24b8b99e8a17a6c5f17067e7f33b21c30fb6b2401e5c2e"),
    DISPATCH: ("intrmotiv-c05-full-student-review-r1.tar", "59c1a7a5c72dbdcb9491fee3959f66ef977711dab0e6be76a13bb84f04981c3b",
               "5f245bf39ee94e61765977c0e97c9049f30fae02ab980ae76bd9d1d238b5652f"),
    PHYSICAL: ("intrmotiv-c05-physical-next-r1.tar", "ba823480fb2e27207d6b17acb1c1ec104fbb148988ee5a6c2e553086be7b58a3",
               "aacdd654931025e330307cb308b55dab81cbccf1e91716ebb1d3deb56daf472b"),
}
RECEIPTS = {
    STUDENT: ("submitted/source_0", "submitted/source_8", "submitted/score"),
    DISPATCH: ("submitted/conditional_registration.json",),
    PHYSICAL: ("submitted/pilot_fresh.json", "submitted/dispatch_full.json"),
}
NAMES = {
    STUDENT: ("gcrl_student_source_0", "gcrl_student_source_8", "gcrl_student_score"),
    DISPATCH: ("student_full_decision",),
    PHYSICAL: ("dgpa_pilot_fresh", "dgpa_dispatch_full"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def files(data):
    """Only regular relative files. Bound both compressed and expanded transport."""
    if len(data) > 256 * 1024**2:
        raise ValueError("Transfer exceeds the lightweight retrieval budget")
    items = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tar:
        size = 0
        for item in tar:
            name = PurePosixPath(item.name)
            size += item.size
            if (not item.isreg() or name.is_absolute() or not name.parts or ".." in name.parts or
                    str(name) != item.name or item.name in items or size > 512 * 1024**2):
                raise ValueError("Invalid archive path, type, duplicate or size")
            items[item.name] = (tar.extractfile(item).read(), item.mode & 0o755)
    return items


def archive(items, compress=False):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz" if compress else "w") as tar:
        for name, data in items.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def unpack(items, destination):
    for name, (data, mode) in items.items():
        path = destination / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
        path.chmod(mode)


def checked_bundle(name, raw):
    _, checksum, manifest = PACKAGES[name]
    if sha(raw) != checksum:
        raise ValueError(f"Wrong archive for {name}")
    items = files(raw)
    listing = items["files.sha256"][0]
    if sha(listing) != manifest:
        raise ValueError(f"Wrong binding for {name}")
    expected = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in listing.decode().splitlines()}
    if set(expected) != set(items) - {"files.sha256"} or any(sha(items[f][0]) != h for f,h in expected.items()):
        raise ValueError("Archive does not match its complete file manifest")
    return items


def command(args, cwd=None):
    return subprocess.check_output(list(map(str,args)), cwd=cwd, text=True, stderr=subprocess.STDOUT)


def verify(path, manifest):
    if sha((path/"files.sha256").read_bytes()) != manifest:
        raise ValueError(f"Existing release differs at {path}")
    command(["sha256sum", "--quiet", "-c", "files.sha256"], path)


def receipt_id(path):
    data = path.read_text().strip()
    if data.startswith("{"):
        rec = json.loads(data)
        data = rec["dispatcher_job"] if "dispatcher_job" in rec else rec["job_id"]
    if not data or not data.isdigit():
        raise ValueError(f"Invalid job receipt {path}")
    return data


def registry_guard(root, name, history):
    receipts = [root/r for r in RECEIPTS[name]]
    known = {receipt_id(r) for r in receipts if r.is_file()}
    unexpected = set(history) - known
    if unexpected:
        raise ValueError(f"Matching Slurm job without a release receipt: {sorted(unexpected)}")
    complete = all(r.is_file() for r in receipts)
    if (not complete and (root / "desktop_registration_attempt.json").exists()):
        raise ValueError(f"An earlier submission may have reached Slurm. Reconcile {name} before retrying.")
    return complete


def register(name):
    root = BASE/name
    with (root/"desktop_registration.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        listing = command(["sacct", "-X", "--noheader", "-P", "-u", "fr_xl1014", "-S", "2026-11-30T12:00:00",
                           "--name", ",".join(NAMES[name]), "--format=JobIDRaw,JobName%60,WorkDir%400"])
        history = [row[0] for line in listing.splitlines() if (row:=line.split("|"))[1] in NAMES[name] and row[2]==str(root)]
        if registry_guard(root, name, history):
            return {r:receipt_id(root/r) for r in RECEIPTS[name]}
        argv = [PYTHON,"schedule.py"] if name!=DISPATCH else [PYTHON,"registration.py"]
        if name == DISPATCH:
            if json.loads(command([PYTHON,"schedule.py"], root)) != json.loads((root/"manifest.json").read_text()):
                raise ValueError("Full-student printed manifest differs from its frozen input")
        if name == PHYSICAL:
            argv.append("pilot")
            canonical, crossings = BASE/"full_analysis_recovery_release_20261130", BASE/"physical_crossings_1130_r1"
            command(["sha256sum","--quiet","-c","source.sha256"], canonical)
            command(["sha256sum","--quiet","-c","files.sha256"], crossings)
            project = BASE.parents[3]
            runtime = project/"SF_hipposlam/runtime"
            os.environ["PYTHONPATH"]=os.pathsep.join(map(str,(canonical, project/"source_first_hit_control_20261127_r3",
                runtime/"torch_cuda_2_9_1", runtime/"controller_terminal_binding_v1")))
            for var, subdir in (("TMPDIR","local_check_tmp"),("XDG_CACHE_HOME","local_check_cache")):
                (root/subdir).mkdir(exist_ok=True)
                os.environ[var]=str(root/subdir)
            test="import sys,pytest,hpc_runs.first_hit_control as p; p.__path__.insert(0,sys.argv[1]); sys.exit(pytest.main(['-q','-p','no:cacheprovider','test_score.py']))"
            (root/"desktop_tests.txt").write_text(command([PYTHON,"-c",test,crossings], root))
        review = command(argv,root)
        json.loads(review)
        (root/"desktop_review.json").write_text(review)
        # Before first mutable call, make uncertainty durable even across lost SSH and Slurm replies.
        with (root/"desktop_registration_attempt.json").open("x") as stream:
            json.dump({"utc":datetime.now(timezone.utc).isoformat(),"review_sha256":sha(review.encode()),"receipts":RECEIPTS[name]},stream)
            stream.flush()
            os.fsync(stream.fileno())
        folder_fd=os.open(root,os.O_DIRECTORY)
        try:
            os.fsync(folder_fd)
        finally:
            os.close(folder_fd)
        (root/"desktop_submission.json").write_text(command(argv+["--submit"], root))
        return {r:receipt_id(root/r) for r in RECEIPTS[name]}


def retained_evidence(warnings, byte_limit=96*1024**2):
    out = {}
    total = 0
    def add(path, *, checksum=None, tail=False, label=None):
        nonlocal total
        key=label or str(path.relative_to(BASE))
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError("No regular result file")
            size=path.stat().st_size
            if (not tail and size>12*1024**2) or total+(min(4500,size) if tail else size)>byte_limit:
                raise ValueError("Optional download budget exceeded")
            with path.open("rb") as f:
                if tail:
                    f.seek(max(0,size-4500))
                data=f.read()
            if checksum and sha(data)!=checksum:
                raise ValueError("Digest mismatch")
            total+=len(data)
            out[key]=data
        except (OSError,ValueError) as error:
            warnings[key]=str(error)
    for release in (TABLE, SCORER, STUDENT, DISPATCH, PHYSICAL):
        root = BASE/release
        for glob in ("files.sha256","submitted/*","jobs/*","pilot_submission.json","pilot_fresh.json",
                     "pilot_gate.json","full_fresh.json","full_original.json","full_submission.json","student_pilot.json",
                     "student_expansion_decision.json","expansion_decision.json","desktop_*.json"):
            for path in root.glob(glob):
                if path.is_file() and not path.name.startswith("."):
                    add(path)
    root = BASE/TABLE
    # Native data stay on the cluster. Retrieve the complete small panel to enable independent local audits.
    packets = [root/"packets/fresh"/f"s{s}_r0"/p/str(c) for s in (0,8) for p in ("one_step","planned","blind") for c in range(16)]
    if all((p/"receipt.json").is_file() for p in packets):
        for path in [root/n for n in ("starts/receipt.json","starts/starts.pt","policy.npz","report.json")]:
            add(path)
        for packet in packets:
            try:
                receipt=json.loads((packet/"receipt.json").read_text())
                add(packet/"trials.jsonl",checksum=receipt["files"]["trials.jsonl"])
                add(packet/"receipt.json")
            except (ValueError,OSError,KeyError) as error:
                warnings[str(packet.relative_to(BASE))]=str(error)
    for release in (TABLE,SCORER):
        for path in (BASE/release/"slurm").glob("*"):
            if path.is_file() and any(j in path.name for j in ORIGINAL):
                add(path,tail=True,label=str(path.relative_to(BASE))+".tail")
    try:
        meta=json.loads((BASE/"main_r1/replay/metadata.json").read_text())
        add(Path(meta["source_run"])/"config.json",checksum=meta["source_config_sha256"],label="c05_original_config.json")
    except (ValueError,OSError,KeyError) as error:
        warnings["c05_original_config.json"]=str(error)
    return out


def emit_record(result, stage):
    result["stage"]=stage
    sys.stdout.buffer.write(b"RECEIPT "+json.dumps(result).encode()+b"\n")
    sys.stdout.buffer.flush()


def store_wire(data, output):
    """Persist complete acknowledgement lines even when the later optional download breaks."""
    final=None
    wire=io.BytesIO(data)
    while line:=wire.readline():
        if line.startswith(b"RECEIPT ") and line.endswith(b"\n"):
            record=json.loads(line[len(b"RECEIPT "):])
            with (output/"remote_receipts.jsonl").open("a") as stream:
                stream.write(json.dumps(record)+"\n")
            final=record
        elif line.startswith(b"ARTIFACTS ") and line.endswith(b"\n"):
            length, checksum=line.decode().split()[1:]
            raw=wire.read()
            if len(raw)!=int(length) or sha(raw)!=checksum:
                return final,"Partial optional archive"
            items=files(raw)
            with TemporaryDirectory(dir=output) as tmp:
                dest=Path(tmp)/"retrieval"
                dest.mkdir()
                unpack(items,dest)
                dest.rename(output/("result_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")))
            return final,None
        else:
            return final,"Interrupted or unexpected transport output"
    return final,"No complete optional archive"


def remote():
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    inputs = files(sys.stdin.buffer.read())
    result={"utc":datetime.now(timezone.utc).isoformat(),"registrations":{},"errors":{}}
    result["original_sacct"]=command(["sacct","-X","--noheader","-P","-j",",".join(ORIGINAL),"--format=JobIDRaw,State,ExitCode,Elapsed"])
    result["original_queue"]=command(["squeue","-h","-u","fr_xl1014","-o","%i %T %S %R"])
    result["completed_original_pilot_commands"]=sum((BASE/TABLE/"packets/fresh"/f"s{s}_r0"/p/str(c)/"receipt.json").is_file()
        for s in (0,8) for p in ("one_step","planned","blind") for c in range(16))
    emit_record(result,"original_accounting")
    preserved=[BASE/TABLE/"submitted"/k for k in ("discover","pilot_fresh_0","pilot_fresh_8")]
    preserved.append(BASE/SCORER/"jobs/pilot_fresh")
    if tuple(receipt_id(path) for path in preserved)!=ORIGINAL:
        raise ValueError("Recorded primary job IDs differ from frozen references")
    verify(BASE/TABLE, "178e63c4daa5928cf019b56ab6c9832d6487b8d1c056259ec5aafee2e6b8b576")
    verify(BASE/SCORER, "3322e8d00eeb26e624d06fa69e5ca9e1be02418baf80aadae9afdadb75117207")
    for name in PACKAGES:
        try:
            items=checked_bundle(name, inputs[name][0])
            root=BASE/name
            if not root.exists():
                with TemporaryDirectory(dir=BASE,prefix=".gc-control-") as temp:
                    prepared=Path(temp)/"release"
                    prepared.mkdir()
                    unpack(items,prepared)
                    (prepared/"slurm").mkdir(exist_ok=True)
                    prepared.rename(root)
            verify(root,PACKAGES[name][2])
            result["registrations"][name]=register(name)
        except Exception as exc:
            result["errors"][name]=str(exc)
            if isinstance(exc,subprocess.CalledProcessError):
                result["errors"][name]+=" "+str(exc.output)[-2500:]
            partial={}
            for relative in RECEIPTS[name]:
                path=BASE/name/relative
                if path.is_file():
                    try:
                        partial[relative]=receipt_id(path)
                    except (OSError,ValueError,KeyError):
                        pass
            if partial:
                result["registrations"][name]=partial
        emit_record(result,"after_"+name)
    emit_record(result,"registrations_complete")
    result["artifact_warnings"]={}
    try:
        out=retained_evidence(result["artifact_warnings"])
    except Exception as exc:
        out={}
        result["artifact_warnings"]["optional_export"]=str(exc)
    out["retrieval.json"]=json.dumps(result,indent=2).encode()
    raw=archive(out,compress=True)
    emit_record(result,"optional_export")
    sys.stdout.buffer.write(f"ARTIFACTS {len(raw)} {sha(raw)}\n".encode()+raw)


def desktop(minutes, input_dir, output):
    # Pin all bundle bytes in memory for the bounded watch, even if scratch is cleaned during a network outage.
    if not 1<=minutes<=240:
        raise ValueError("Watch window must be between 1 and 240 minutes")
    inputs={k:(input_dir/v[0]).read_bytes() for k,v in PACKAGES.items()}
    for name, raw in inputs.items():
        checked_bundle(name, raw)
    body=archive(inputs)
    source=Path(__file__).resolve().read_text()
    output.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    def log(**row):
        rec=json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),**row))
        with (output/"monitor.jsonl").open("a") as f:
            f.write(rec+"\n")
        print(rec,flush=True)
    with (output/".desktop_lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        log(state="watching",details=dict(pid=os.getpid(),window_minutes=minutes,bundles={k:sha(v) for k,v in inputs.items()}))
        while time.monotonic()-start<minutes*60:
            observations={}
            for host in HOSTS:
                try:
                    with socket.create_connection((host,22),timeout=5) as sock:
                        if not sock.recv(128).startswith(b"SSH-"):
                            raise OSError("No SSH server greeting")
                    observations[host]="ssh_greeting"
                    break
                except OSError as exc:
                    observations[host]=str(exc)
            log(state="tcp_probe",hosts=observations)
            if observations.get(host)=="ssh_greeting":
                ssh=["ssh","-F","/dev/null","-o","IdentityAgent=none","-o","IdentitiesOnly=yes","-o","BatchMode=yes",
                     "-o","StrictHostKeyChecking=yes","-o","ConnectTimeout=15","-i",str(Path.home()/".ssh/id_ed25519_NEMO2_v2"),
                     "fr_xl1014@"+host,shlex.join([PYTHON,"-c",source,"--remote"])]
                try:
                    result=subprocess.run(ssh,input=body,capture_output=True,timeout=390)
                except subprocess.TimeoutExpired as exc:
                    rec,warning=store_wire(exc.stdout or b"",output)
                    log(state="stopped_after_single_ssh_timeout",summary=rec,warning=warning)
                    return 2
                rec,warning=store_wire(result.stdout,output)
                if result.returncode or rec is None or rec.get("stage") not in ("registrations_complete","optional_export"):
                    log(state="stopped_after_single_ssh",code=result.returncode,summary=rec,
                        diagnostic=result.stderr.decode(errors="replace")[-1800:],warning=warning)
                    return 2
                log(state="reconciled",summary=rec,optional_download_warning=warning)
                return int(bool(rec["errors"]))
            time.sleep(min(120,max(0,minutes*60-(time.monotonic()-start))))
        log(state="window_expired_before_authentication")
        return 3


if __name__=="__main__":
    if sys.argv[1:] == ["--remote"]:
        remote()
    else:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--minutes",type=int,default=60)
        parser.add_argument("--input-dir",type=Path,default=Path("/tmp"))
        parser.add_argument("--output",type=Path,required=True)
        args=parser.parse_args()
        sys.exit(desktop(args.minutes,args.input_dir,args.output))
