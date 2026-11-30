"""Draw the two DG commands from the first fresh DG0 start under each frozen policy."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from hpc_runs.first_hit_control.trace_analysis import file_hash, load_field, trace_arrays

HERE = Path(__file__).resolve().parent
CONT = HERE.parents[1]
sys.path.insert(0, str(CONT / "physical_audit"))
from score import read_command

POLICIES = {"one_step": "Choose by next landmark", "planned": "Plan multiple moves",
            "distilled": "Original actor trained to imitate", "blind": "Ignore the command"}
GOALS = (4, 11)
COLORS = {4: "#005A91", 11: "#B14D0A"}


def read(path):
    return json.loads(path.read_text())


def extract(root, field_path):
    table = root / "action_model_native_20261130_r1"
    student = root / "action_model_distilled_native_20261130_r1"
    audit = CONT.parent / "runtime/field_reuse_audit.json"
    field = load_field(audit, field_path, 16)
    receipt = file_hash(table / "starts/receipt.json")
    if receipt != read(table / "pilot_gate.json")["starts_receipt_sha256"]:
        raise ValueError("Start receipt differs from the reported pilot")
    table_hash = read(CONT / "randomized_native/report.json")["policy_sha256"]
    actor_hash = read(CONT / "planner_distillation/fit/native.json")["students"]["decoder_and_final_layer"]["weights_sha256"]
    bounds = field["bounds"]
    data = dict(extent=np.array([bounds.x_min, bounds.x_max, bounds.y_min, bounds.y_max]),
                occupancy=field["occupancy"], fields=field["components"][:, :, GOALS])
    records = []
    start = None
    for policy in POLICIES:
        folder = student if policy == "distilled" else table
        binding = [receipt, actor_hash if policy == "distilled" else table_hash]
        for goal in GOALS:
            key = ("fresh", 0, 0, policy, goal)
            row, checked = read_command(folder, binding, key)
            pose, _, _ = trace_arrays(row, 16)
            initial = (row["prefix_seed"], row["prefix_actions"], row["trajectory"][0]["position"],
                       row["trajectory"][0]["rotation"], row["trajectory"][0]["dg"])
            if start is None:
                start = initial
            if start != initial or initial[0] != 51000 or not row["exact_start_verified"]:
                raise ValueError("Routes do not share the sealed fresh DG0 history")
            records.append(dict(policy=policy, command=goal, decisions=row["elapsed"], hit=row["hit"],
                                terminal_unknown=row["successor_unknown"], packet_receipt_sha256=checked))
            data[f"{policy}_{goal}"] = pose[:, :2].copy()
    info = dict(cohort="fresh", source=0, repeat=0, seed=start[0], prefix=start[1], starts_sha256=receipt,
                atlas_sha256=file_hash(field_path), table_sha256=table_hash, actor_sha256=actor_hash, rows=records)
    return data, info


def render(data, info, dest):
    font = Path(font_manager.findfont("DejaVu Sans", fallback_to_default=False))
    if font.suffix.lower() not in (".ttf", ".otf"):
        raise ValueError("A scalable font is required")
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                         "font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    # Background shows surveyed support and the union of independently mapped fields for each identity.
    occupancy, fields = data["occupancy"], data["fields"]
    cells = np.where(occupancy > 0, 1, 0)
    cells += (fields[:, :, 0] > 0) + 2 * (fields[:, :, 1] > 0)
    palette = ListedColormap(["#e6e7e9", "#ffffff", "#b4d5e4", "#f7d1af", "#d8c9d6"])
    extent = data["extent"]
    records = {(r["policy"], r["command"]): r for r in info["rows"]}
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 10), sharex=True, sharey=True)
    fig.subplots_adjust(left=.105, right=.985, bottom=.15, top=.89, hspace=.37, wspace=.14)
    for i, (ax, (policy, title)) in enumerate(zip(axes.flat, POLICIES.items())):
        ax.set_facecolor("#e6e7e9")
        ax.imshow(cells.T, origin="lower", extent=extent, cmap=palette, interpolation="nearest", vmin=0, vmax=4)
        captions = []
        for goal in GOALS:
            row, points = records[policy, goal], data[f"{policy}_{goal}"]
            # A relocation above the canonical telemetry cutoff breaks a displayed spatial segment.
            jumps = np.flatnonzero(np.linalg.norm(np.diff(points, axis=0), axis=1) > 250) + 1
            for segment in np.split(points, jumps):
                ax.plot(*segment.T, color=COLORS[goal], linestyle="-" if goal == 4 else (0, (3, 2)),
                        linewidth=2.2 if goal == 4 else 1.8, alpha=.94)
            ax.scatter(*points[-1], s=46, marker="o" if row["hit"] else "x", c=COLORS[goal], zorder=4)
            status = "hit" if row["hit"] else "time limit" if not row["terminal_unknown"] else "censored"
            captions.append(f"DG{goal} {status} at {row['decisions']}")
        ax.scatter(*points[0], s=60, marker="*", color="#24282e", zorder=5)
        ax.set_title(title, pad=20, fontweight="bold")
        ax.text(.5, 1.006, " · ".join(captions), ha="center", va="bottom",
                fontsize=12, transform=ax.transAxes)
        ax.set(xlim=(extent[0]-50, extent[1]+50), ylim=(extent[2]-50, extent[3]+50),
               xticks=[500,1000,1500], yticks=[500,1000,1500],
               aspect="equal")
        if i % 2 == 0:
            ax.set_ylabel("Y (world units)")
        if i >= 2:
            ax.set_xlabel("X (world units)")
    fig.suptitle("Two commands from the same DMLab start", y=.982, fontsize=21, fontweight="bold")
    legend = [Line2D([],[],color=COLORS[g], linestyle="-" if g == 4 else "--", lw=2.5,
                     label=f"Request DG{g}") for g in GOALS]
    legend += [Line2D([],[],color="#24282e",ls="",marker="*",ms=12,label="Start"),
               Line2D([],[],color="#24282e",ls="",marker="o",ms=7,label="Winner hit"),
               Line2D([],[],color="#24282e",ls="",marker="x",ms=8,label="Time limit"),
               Patch(facecolor="#e6e7e9",label="Unsurveyed"),
               Patch(facecolor="#b4d5e4",label="DG4 field"),Patch(facecolor="#f7d1af",label="DG11 field")]
    fig.legend(handles=legend, ncol=4, loc="lower center", bbox_to_anchor=(.53,.001),
               frameon=False, fontsize=13)
    fig.savefig(dest/"routes.svg", bbox_inches="tight")
    fig.savefig(dest/"routes.png", dpi=230, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packets", type=Path)
    parser.add_argument("--atlas", type=Path)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if bool(args.packets) != bool(args.atlas):
        parser.error("Supply both the authenticated pilot packets directory and the independently pinned atlas")
    if args.packets:
        arrays, metadata = extract(args.packets, args.atlas)
        np.savez_compressed(args.output/"routes.npz", **arrays)
        (args.output/"inputs.json").write_text(json.dumps(metadata, indent=2)+"\n")
    with np.load(args.output/"routes.npz") as arrays:
        render(arrays, read(args.output/"inputs.json"), args.output)
