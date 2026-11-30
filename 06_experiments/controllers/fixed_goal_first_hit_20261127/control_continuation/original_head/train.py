"""Compare final-layer-only and complete original-decoder refits on immediate factual outcomes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.stationary_replay_cli import construct_stationary, RUNTIME_FILES
from hpc_runs.first_hit_control.support_analysis import certified_layout, file_hash

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "action_duration"))
from score import cluster_interval, score_order


def compare(replay, runtime, output):
    if output.exists():
        raise FileExistsError(output)
    receipt = json.loads((HERE.parent / "randomized_native/report.json").read_text())
    meta = json.loads((replay / "metadata.json").read_text())
    audit = {name: file_hash(replay / name) for name in ("replay.npz", "metadata.json", "decoder_state.pt")}
    if (audit["replay.npz"] != receipt["replay_sha256"] or audit["metadata.json"] != receipt["metadata_sha256"]
            or audit["decoder_state.pt"] != meta["decoder_state_sha256"]):
        raise ValueError("Actor or replay differs from the original study")
    layout, expanded, actions = certified_layout(meta)
    source = torch.load(replay / "decoder_state.pt", map_location="cpu", weights_only=True)
    snapshot = dict(source, eligibility=meta["eligibility"], fit_config={"horizon": 1}, gamma=.99)
    with np.load(replay / "replay.npz") as data:
        flag = data["random_action"]
        episodes = data["episode_id"]
        train_all, test_all = episode_split(episodes, 1/3, 99)
        train, test = train_all[flag[train_all]], test_all[flag[test_all]]
        if not data["successor_valid"][flag].all() or np.unique(episodes[test]).tolist() != receipt["test_episodes"]:
            raise ValueError("Uncertified successor or different holdout episodes")
        rows = np.concatenate([train, test])
        core = torch.from_numpy(data["core"][rows])
        action = torch.from_numpy(data["action"][rows])
        successor = torch.from_numpy(data["successor_dg"][rows])
    count = len(train)
    goals = torch.arange(layout.goals)
    current_dg = core[:, :expanded*layout.goals:expanded]
    current = torch.where(current_dg.max(1).values > 0, current_dg.argmax(1), layout.goals)
    next_id = torch.where(successor.max(1).values > 0, successor.argmax(1), layout.goals)
    labels = (next_id[:, None] == goals).float()
    usable = current[:, None] != goals
    test_local = np.arange(count, len(rows))
    blocks = np.unique(episodes[test], return_inverse=True)[1]
    draws = np.random.default_rng(311).integers(blocks.max()+1, size=(2000, blocks.max()+1))
    times = np.where(labels[test_local].numpy() == 1, 1, 2)
    def evaluate(model):
        with torch.no_grad():
            chosen = np.concatenate([model.all_goals(core[subset]).argmax(-1).numpy()
                                     for subset in np.array_split(test_local, 60)])
        eligible, own, other = score_order(times, current[test_local].numpy(), chosen, action[test_local].numpy(),
                                           actions, 1)
        delta = own - other
        n = eligible.sum()
        return dict(own=float(own.sum()/n), alternate=float(other.sum()/n), difference=float(delta.sum()/n),
                    interval=cluster_interval(delta.sum(1), eligible.sum(1), blocks, draws),
                    per_goal_difference=(delta.sum(0)/eligible.sum(0)).tolist(),
                    per_goal_denominators=eligible.sum(0).tolist())
    output.mkdir(parents=True)
    fits = {}
    for key in ("final_layer", "decoder_and_final_layer"):
        torch.manual_seed(99)
        model = construct_stationary(snapshot, runtime)
        model.decoder.load_state_dict(source["decoder_state_dict"], strict=True)
        model.action_parameterization.load_state_dict(source["action_head_state_dict"], strict=True)
        if not fits:
            fits["donor_unchanged"] = evaluate(model)
        model.decoder.requires_grad_(key != "final_layer")
        opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=.0003)
        rng = np.random.default_rng(99)
        for epoch in range(16):
            order = rng.permutation(count)
            for start in range(0, count, 128):
                batch = order[start:start+128]
                prediction = model.all_goals(core[batch])
                logits = prediction.gather(2, action[batch, None, None].expand(-1, layout.goals, 1)).squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits[usable[batch]], labels[batch][usable[batch]])
                opt.zero_grad()
                loss.backward()
                opt.step()
        fits[key] = evaluate(model)
        file = output / (key+".pt")
        torch.save(model.state_dict(), file)
        fits[key]["weights_sha256"] = file_hash(file)
    report = dict(replay_inputs=audit, training_rows=count, test_rows=len(test), models=fits,
                  protocol_sha256=file_hash(HERE / "protocol.md"), code_sha256=file_hash(__file__),
                  evaluator_sha256=file_hash(HERE.parent / "action_duration/score.py"),
                  runtime_sha256={n:file_hash(runtime/n) for n in RUNTIME_FILES})
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("replay", "runtime", "output"):
        parser.add_argument("--"+flag, required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    compare(args.replay, args.runtime, args.output)
