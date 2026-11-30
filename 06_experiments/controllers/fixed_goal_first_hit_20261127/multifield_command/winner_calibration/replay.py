"""Reconstruct the processed DG series from frozen, ordered, taped observations."""
import json
import os
from pathlib import Path
import sys

import gymnasium as gym
import numpy as np
import torch
from sample_factory.utils.attr_dict import AttrDict
from sample_factory.model.actor_critic import create_actor_critic
from sf_shared.checkpoints import load_checkpoint_dict
from sf_working_directories.IntrMotiv.dmlab.train_hipposlam import register_dmlab_components
from sf_working_directories.IntrMotiv.evaluation import observation_panel, place_fields
from hpc_runs.first_hit_control.detectors import detector_hits
from hpc_runs.first_hit_control.collector import file_hash
from hpc_runs.first_hit_control.dmlab_evaluate import module_hash


def run(output):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("This replay uses an allocated NEMO CPU job")
    audit=json.loads(Path("field_reuse_audit.json").read_text())["artifacts"]
    paths = {key:Path(audit[key]["path"]) for key in ("checkpoint", "source_config",
                                                      "common_panel_observations", "common_panel_fields")}
    hashes = {key:file_hash(path) for key,path in paths.items()}
    if any(hashes[key]!=audit[key]["sha256"] for key in paths):
        raise ValueError("Donor, config, panel or amplitude field bytes differ from the declared audit")
    cfg=AttrDict(json.loads(paths["source_config"].read_text()))
    cfg.device, cfg.use_jit, cfg.eval_deterministic = "cpu",False,True
    cfg.transfer_freeze_dg=True
    if not(cfg.depth_sensor and cfg.with_number_instruction):
        raise ValueError("Expected numeric map instruction and RGBD donor")
    if getattr(cfg,"dg_goal_input","none") == "write":
        raise ValueError("An unstated goal could affect the replayed DG code")
    with np.load(paths["common_panel_observations"],allow_pickle=False) as archive:
        shape=archive["obs_obs"].shape
        if shape!=(10001,1,4,72,96) or archive['obs_INSTR'].shape!=(10001,1,1):
            raise ValueError("RGBD or instruction sequence changed")
    # Channel-first dimensions are those recorded after the Gym reshape wrapper.
    # The donor actor strips privileged telemetry_pose before model inference.
    space = gym.spaces.Dict(dict(
        obs=gym.spaces.Box(0,255,shape[2:],np.uint8), INSTR=gym.spaces.Box(0,5,(1,),np.int32),
        pos=gym.spaces.Box(-100,2500,(3,),np.float64),rot=gym.spaces.Box(-1000,1000,(3,),np.float64),
        telemetry_pose=gym.spaces.Box(-np.inf,np.inf,(3,),np.float32),
        prev_action=gym.spaces.Box(0,5,(1,),np.int32)))
    register_dmlab_components()
    torch.manual_seed(99)
    torch.set_num_threads(1)
    actor=create_actor_critic(cfg,space,gym.spaces.Discrete(5))
    actor.model_to_device(torch.device("cpu"))
    actor.load_state_dict(load_checkpoint_dict(paths["checkpoint"],torch.device("cpu"))["model"], strict=True)
    actor.eval().requires_grad_(False)
    before=module_hash(actor)
    graph_before=module_hash(actor.core.policy_graph)
    pose,dg,logits=observation_panel.replay_observations(actor,cfg,paths["common_panel_observations"],torch.device("cpu"))
    graph_after=module_hash(actor.core.policy_graph)
    after=module_hash(actor)
    output.mkdir()
    # Store the intermediate on workspace even if a parity test fails; no second
    # model replay is needed to diagnose array layout or normalization differences.
    np.savez_compressed(output/"series.npz",pose=pose[["x","y","rot_y"]].to_numpy(),episode=pose["num_traj"].to_numpy(),
                        dg=dg,logits=logits)
    measured=dict(actor_before=before,actor_after=after,graph_before=graph_before,graph_after=graph_after,
                  inputs=hashes,processed_dg_shape=list(dg.shape),episodes=int(pose['num_traj'].nunique()),
                  observation_panel_source_sha256=file_hash(observation_panel.__file__),
                  source_file=observation_panel.__file__,series_sha256=file_hash(output/"series.npz"))
    if before!=after or graph_before!=graph_after:
        (output/"failed_frozen_gate.json").write_text(json.dumps(measured,indent=2))
        raise RuntimeError("Frozen replay changed actor or graph")
    occ, means, _, active=place_fields.compute_place_fields(pose,dg,19)
    _,pre,_,_=place_fields.compute_pre_threshold_maps(pose,logits,19)
    with np.load(paths["common_panel_fields"],allow_pickle=False) as field:
        checks={}
        for key,observed in (("occupancy",occ),("rate_maps",means),("active_fraction",active),
                             ("pre_threshold_rate_maps",pre)):
            expected=field[key]
            checks[key]=dict(shape=list(expected.shape),max_abs=float(np.nanmax(np.abs(expected-observed))),
                             passed=bool(np.allclose(expected,observed,rtol=1e-4,atol=1e-5,equal_nan=True)))
        # Explicit independent post-inhibition array, saved with zero-filled unvisited bins.
        expected=field["post_inhibition_rate_maps"]
        checks["post_inhibition_rate_maps"]=dict(max_abs=float(np.max(np.abs(expected-np.nan_to_num(means)))),
                passed=bool(np.allclose(expected,np.nan_to_num(means),rtol=1e-4,atol=1e-5)))
    measured["checks"]=checks
    measured["all_pass"]=all(c["passed"] for c in checks.values())
    measured["post_input_hashes_equal"]=all(file_hash(path)==hashes[key] for key,path in paths.items())
    (output/"parity.json").write_text(json.dumps(measured,indent=2)+"\n")
    if not(measured["all_pass"] and measured["post_input_hashes_equal"]):
        raise ValueError("Reference input or amplitude/logit map parity failed")


if __name__=="__main__":
    run(Path(sys.argv[1]))
