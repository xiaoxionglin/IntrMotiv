from argparse import ArgumentParser
import json
from pathlib import Path
from submit import submit

if __name__ == "__main__":
    parser=ArgumentParser()
    parser.add_argument("--submit",action="store_true")
    root=Path(__file__).resolve().parent
    jobs=[("collect",0,[])]
    for row in json.loads((root/"coverage.json").read_bytes()):
        if row["pooled_missing"]:
            jobs.append(("complete",row["block"],[row["action"],*row["pooled_missing"]]))
    submit(parser.parse_args().submit,jobs=jobs,root=root,job_prefix="dg_fill")
