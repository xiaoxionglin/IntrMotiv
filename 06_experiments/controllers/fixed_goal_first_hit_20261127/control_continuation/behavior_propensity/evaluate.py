"""Two-action native command effects using the frozen collector's full mixture."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from hpc_runs.first_hit_control import collector
from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable
from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.stationary_replay_cli import construct_stationary
from hpc_runs.first_hit_control.support_analysis import certified_layout, file_hash

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from two_action.estimate import effects, paired_terms, support


def read(path):
    return json.loads(path.read_text())


def source_audit(replay, runtime, sf_git, fit, meta):
    launch = read(STUDY/"runtime/remote_preflight.json")["selected_donor"]
    release = read(STUDY/"runtime/stationary_launch/release_manifest.json")["files_sha256"]
    receipt = read(HERE.parent/"planner_distillation/fit/native.json")
    inputs = {k:file_hash(replay/k) for k in ("replay.npz","decoder_state.pt","metadata.json")}
    if (inputs != receipt["inputs"] or inputs["replay.npz"] != fit["replay_sha256"] or
            inputs["decoder_state.pt"] != meta["decoder_state_sha256"] or
            meta["checkpoint_sha256"] != launch["checkpoint_sha256"] or meta["source_config_sha256"] != launch["config_sha256"] or
            file_hash(collector.__file__) != meta["collector_sha256"] or
            meta["model_sha256_before"] != meta["model_sha256_after"]):
        raise ValueError("Frozen inputs or collector certificate differ")
    flags = {"controller_learning":"ppo", "intrinsic_goal_mode":"none", "hrl_behavior_mode_condition":False,
             "hrl_goal_conditioning":"legacy", "ca3_state_readout_mode":"off", "dg_goal_input":"none"}
    if any(launch["config"][k] != v for k,v in flags.items()) or meta["random_action_probability"] != .2:
        raise ValueError("Collector actor branch or override probability differs")
    sources = {}
    for path, sha in receipt["runtime_sha256"].items():
        if file_hash(runtime/path) != sha or sha != release[path]:
            raise ValueError(f"Saved arithmetic differs from native release: {path}")
        sources[path] = sha
    commit = "be781d99f631f7794d9fe9a5f8e3b8145876a3fe"
    for path in ("sf_working_directories/IntrMotiv/dmlab/custom_actor_critic.py",
                 "sf_working_directories/IntrMotiv/dmlab/train_hipposlam.py", "sample_factory/model/actor_critic.py",
                 "sample_factory/algo/sampling/batched_sampling.py", "sf_working_directories/IntrMotiv/evaluation/place_fields.py"):
        blob = "c365f7ddd43d98181377673f80240d495247c935" if path.endswith("place_fields.py") else f"{commit}:{path}"
        raw = subprocess.check_output(["git", "-C", str(sf_git), "cat-file", "blob", blob])
        sha = hashlib.sha256(raw).hexdigest()
        if sha != release[path]:
            raise ValueError(f"Sampling source differs from native release: {path}")
        sources[path] = sha
    return dict(inputs=inputs, flags=flags, sources=sources, collector_sha256=file_hash(collector.__file__),
                donor_checkpoint=launch["checkpoint_sha256"], donor_config=launch["config_sha256"])


def mixture_terms(current, first_win, second_win, pi, next_pi, action, next_action, live, mu, next_mu):
    """Each mixture probability concerns a factual primitive action, common to all commands."""
    raw = paired_terms(current, first_win, second_win, pi, next_pi, action, next_action,
                       live, live, 1, 1.)
    weight1 = 1/mu[:,None]
    weight12 = weight1 / next_mu[:,None]
    result = {key:tuple(x*w for x in raw[key]) for key,w in
              (("first",weight1),("incremental",weight12),("second_choice_given_first_target",weight12))}
    result["cumulative"] = tuple(a+b for a,b in zip(result["first"],result["incremental"]))
    result.update(eligible=raw["eligible"], pairs=raw["pairs"],
                  own_support=raw["own_support"]*weight12, rival_support=raw["rival_support"]*weight12)
    return result


def calibration(probs, action, mask):
    p, a = probs[mask], action[mask]
    count = np.bincount(a, minlength=p.shape[1])
    expected = p.sum(axis=0)
    variance = (p*(1-p)).sum(axis=0)
    argmax = p.argmax(axis=1)
    confidence = p.max(axis=1)
    # Stratify by pre-action confidence, keeping ties together.
    bins = np.searchsorted([.5,.75,.9,.99],confidence,side="right")
    reliability = []
    for group in np.unique(bins):
        subset = bins == group
        reliability.append(dict(bin=int(group), n=int(subset.sum()),
                                mean_confidence=float(confidence[subset].mean()),
                                observed_modal_rate=float((argmax[subset] == a[subset]).mean())))
    return dict(n=len(a), observed=count.tolist(), expected=expected.tolist(), modal_calibration=reliability,
                standardized_martingale_residual=((count-expected)/np.sqrt(variance)).tolist(),
                mean_log_loss=float(-np.log(p[np.arange(len(a)),a]).mean()))


def run(replay, runtime, sf_git, output):
    fit_dir = HERE.parent / "randomized_native"
    model_dir = HERE.parent / "planner_distillation/fit"
    fit, original = read(fit_dir/"report.json"), read(model_dir/"native.json")
    meta = read(replay/"metadata.json")
    audit = source_audit(replay,runtime,sf_git,fit,meta)
    planned, student = fit_dir/"policy.npz", model_dir/"decoder_and_final_layer.pt"
    if file_hash(planned) != fit["policy_sha256"] or file_hash(student) != original["students"]["decoder_and_final_layer"]["weights_sha256"]:
        raise ValueError("Prescribed controllers differ from their frozen artifacts")
    layout, expanded, actions = certified_layout(meta)
    snapshot = torch.load(replay/"decoder_state.pt", map_location="cpu", weights_only=True)
    if (snapshot["action_head_class"] != "ActionParameterizationDefault" or snapshot["decoder_class"] != "MlpDecoderJit"
            or snapshot["action_count"] != 5 or snapshot["decoder_config"]["use_jit"]):
        raise ValueError("Unexpected collection decoder/action distribution")
    model = construct_stationary(dict(snapshot, eligibility=meta["eligibility"], fit_config={"horizon":1}, gamma=.99), runtime)
    model.decoder.load_state_dict(snapshot["decoder_state_dict"], strict=True)
    model.action_parameterization.load_state_dict(snapshot["action_head_state_dict"], strict=True)
    model.eval()
    with np.load(replay/"replay.npz") as data:
        episode, done_all, valid = data["episode_id"], data["physical_done"], data["successor_valid"]
        _, rows = episode_split(episode, 1/3, 99)
        eps, live = episode[rows], ~done_all[rows]
        if (np.unique(eps).tolist() != fit["test_episodes"] or not valid[rows].all() or
                not np.array_equal(episode[1:] != episode[:-1], done_all[:-1])):
            raise ValueError("Episode or native successor mismatch")
        next_local = np.arange(len(rows)) + live.astype(int)
        if ((next_local >= len(rows)).any() or not np.array_equal(rows[next_local], rows + live.astype(int)) or
                not np.array_equal(eps,eps[next_local])):
            raise ValueError("Missing live second action")
        core = torch.from_numpy(data["core"][rows])
        current, states = state_codes(core.numpy(),layout.goals,expanded)
        dg = data["successor_dg"][rows]
        winners = np.where(dg.max(axis=1)>0, dg.argmax(axis=1), layout.goals)
        if not np.array_equal(winners[live],current[next_local[live]]):
            raise ValueError("Pre-action core does not align with the preceding successor")
        action, randomized = data["action"][rows],data["random_action"][rows]
    with torch.no_grad():
        # Reproduce CPU batch size one and leave the ORIGINAL goal slice intact.
        donor = np.stack([model.action_parameterization(model.decoder(x[None]))[1].probs[0].numpy() for x in core])
        model.load_state_dict(torch.load(student, map_location="cpu", weights_only=True),strict=True)
        student_actions = np.concatenate([model.all_goals(x).argmax(-1).numpy() for x in core.split(128)])
    donor = donor.astype(np.float64)
    donor /= donor.sum(axis=1,keepdims=True)  # multinomial treats its finite-precision inputs as relative weights
    mix = .2/actions + .8*donor
    mu = mix[np.arange(len(rows)),action]
    uniform = np.full_like(donor,1/actions)
    with np.load(planned) as table:
        pi = table["planned_action"]
    blind = ActionTable(pi,layout,expanded,actions,blind=True).actions.numpy()
    report = dict(design_sha256=file_hash(HERE/"design.md"), code_sha256=file_hash(__file__), binding=audit,
                  planner_sha256=file_hash(planned), student_sha256=file_hash(student), episodes=np.unique(eps).tolist(),
                  origins=len(rows), terminals=int((~live).sum()), calibrated=dict(
                      non_override=calibration(donor,action,~randomized), override=calibration(uniform,action,randomized),
                      all_mixture=calibration(mix,action,np.ones(len(rows),bool))),
                  factual_probability_range=[float(mu.min()),float(mu.max())],
                  max_inverse_weight=float((1/mu).max()),
                  max_inverse_path_weight=float(np.max(1/(mu[live]*mu[next_local[live]]))), policies={})
    output.mkdir(exist_ok=True,parents=True)
    artifact = output/"heldout_probabilities.npz"
    np.savez_compressed(artifact,rows=rows,donor=donor,mixture=mix)
    report["probabilities_sha256"] = file_hash(artifact)
    draws = np.random.default_rng(311).integers(len(np.unique(eps)),size=(2000,len(np.unique(eps))))
    teacher_contrast = None
    for name,selected in (("planner",pi[states]),("decoder_student",student_actions),("blind",blind[states])):
        terms = mixture_terms(current,winners,winners[next_local],selected,selected[next_local],action,action[next_local],
                              live,mu,mu[next_local])
        eligible = terms["eligible"]
        result = {k:effects(terms[k],eligible,eps,draws) for k in
                  ("first","incremental","cumulative","second_choice_given_first_target")}
        own, alternate = terms["cumulative"]
        if name == "planner":
            teacher_contrast = own-alternate
        if name == "decoder_student":
            paired = effects((own-alternate,teacher_contrast),eligible,eps,draws)
            result["difference_from_teacher"] = dict(delta=paired["delta"],interval=paired["interval"])
        result.update(requests=int(eligible.sum()), pairs=terms["pairs"], per_goal_requests=eligible.sum(axis=0).tolist(),
                      own_support=support(terms["own_support"],eps), rival_support=support(terms["rival_support"],eps),
                      own_new_winning_origins=(terms["incremental"][0]>0).sum(axis=0).tolist())
        if name == "blind" and any(np.max(np.abs(terms[k][0]-terms[k][1]))>1e-12 for k in
                                   ("first","incremental","cumulative","second_choice_given_first_target")):
            raise ValueError("Blind effect is nonzero")
        report["policies"][name] = result
    (output/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("replay","runtime","sf-git","output"):
        parser.add_argument("--"+key,type=Path,required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.replay,args.runtime,args.sf_git,args.output)
