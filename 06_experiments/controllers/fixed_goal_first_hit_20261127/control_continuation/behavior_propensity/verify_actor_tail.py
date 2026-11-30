"""Verify the saved factual propensities through the donor's configured actor tail."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from hpc_runs.first_hit_control.stationary_replay_cli import construct_stationary
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import file_hash

HERE = Path(__file__).resolve().parent
CUSTOM = "sf_working_directories/IntrMotiv/dmlab/custom_actor_critic.py"
BASE = "sample_factory/model/actor_critic.py"
COMMIT = "be781d99f631f7794d9fe9a5f8e3b8145876a3fe"


def verify(config, replay, runtime, sf_git):
    from sample_factory.model import actor_critic

    stored = json.loads((HERE/"fit/report.json").read_text())
    binding = stored["binding"]
    meta = json.loads((replay/"metadata.json").read_text())
    if file_hash(config) != meta["source_config_sha256"] or file_hash(config) != binding["donor_config"]:
        raise ValueError("Unexpected original donor config")
    if any(file_hash(replay/name) != checksum for name,checksum in binding["inputs"].items()):
        raise ValueError("Reconstruction inputs differ from the replay certificate")
    for name, checksum in binding["sources"].items():
        if (runtime/name).is_file() and file_hash(runtime/name) != checksum:
            raise ValueError(f"Certified runtime changed for {name}")
    if file_hash(actor_critic.__file__) != binding["sources"][BASE]:
        raise ValueError("Imported base actor differs from the collection source")
    cfg = json.loads(config.read_text())
    expected = dict(binding["flags"], actor_critic_share_weights=True, distance_learning=True, double_value=False,
                    hrl_exploration_policy="shared", intrinsic_goal_controller="shared", ppo_dg_gradient="stop")
    if any(cfg[k] != v for k,v in expected.items()):
        raise ValueError("Donor uses a different actor or worker path")
    snapshot = torch.load(replay/"decoder_state.pt", map_location="cpu", weights_only=True)
    fitted = construct_stationary(dict(snapshot, eligibility=meta["eligibility"], fit_config={"horizon":1}, gamma=.99), runtime)
    fitted.decoder.load_state_dict(snapshot["decoder_state_dict"], strict=True)
    fitted.action_parameterization.load_state_dict(snapshot["action_head_state_dict"], strict=True)
    with TemporaryDirectory() as tmp:
        source = Path(tmp)/"original_custom_actor_critic.py"
        source.write_bytes(subprocess.check_output(["git","-C",str(sf_git),"cat-file","blob",f"{COMMIT}:{CUSTOM}"]))
        if file_hash(source) != binding["sources"][CUSTOM]:
            raise ValueError("Original actor differs from collection")
        spec = importlib.util.spec_from_file_location("c05_original_shared_actor",source)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        cls = mod.IntrMotivActorCriticSharedWeights
        actor = cls.__new__(cls)
        torch.nn.Module.__init__(actor)
        actor.core = SimpleNamespace(core_output_size=fitted.ca3_width, readout_mode="off", dg_goal_modulation=None)
        actor.ppo_dg_gradient, actor.controller_learning = cfg["ppo_dg_gradient"], cfg["controller_learning"]
        actor.separate_goal_controllers = cfg["intrinsic_goal_controller"] == "separate"
        actor.separate_exploration = cfg["hrl_exploration_policy"] == "separate"
        actor.decoder, actor.action_parameterization = fitted.decoder, fitted.action_parameterization
        # The critic has no edge into the action distribution. Its scalar output is not evaluated here.
        actor.critic_linear = torch.nn.Linear(actor.decoder.get_out_size(), 1)
        actor.eval()
        prop = HERE/"fit/heldout_probabilities.npz"
        if file_hash(prop) != stored["probabilities_sha256"]:
            raise ValueError("Archived probabilities differ from the original estimates")
        with np.load(prop) as saved, np.load(replay/"replay.npz") as data, torch.inference_mode():
            _, rows = episode_split(data["episode_id"], 1/3, 99)
            if not np.array_equal(rows, saved["rows"]) or len(rows) != stored["origins"]:
                raise ValueError("Held-out episode coverage differs from the original estimates")
            core = torch.from_numpy(data["core"][rows])
            observed = []
            torch.manual_seed(99)
            for x in core:
                actor.forward_tail(x[None], values_only=False, sample_actions=True)
                observed.append(actor.last_action_distribution.probs[0].numpy())
            donor = np.asarray(observed,dtype=np.float64)
            donor /= donor.sum(axis=1, keepdims=True)
            epsilon = meta["random_action_probability"]
            mixture = (1-epsilon)*donor + epsilon/actor.action_parameterization.distribution_linear.out_features
            if not np.array_equal(donor,saved["donor"]) or not np.array_equal(mixture,saved["mixture"]):
                raise ValueError("Factual action probabilities differ from the stored estimates")
    return dict(config_sha256=file_hash(config), selected_class=cls.__name__, verified_flags=expected,
                collection_use_jit=snapshot["decoder_config"]["use_jit"], training_use_jit=cfg["use_jit"],
                archived_actor_sha256=binding["sources"][CUSTOM], base_actor_sha256=binding["sources"][BASE],
                verified_saved_probabilities_sha256=file_hash(prop), heldout_rows=len(core), actions=donor.shape[1],
                donor_and_mixture_exact=True, check_sha256=file_hash(Path(__file__)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("config","replay","runtime","sf-git","output"):
        p.add_argument("--"+key, required=True,type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = verify(args.config,args.replay,args.runtime,args.sf_git)
    with args.output.open("x") as out:
        out.write(json.dumps(result,indent=2)+"\n")
