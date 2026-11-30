"""Train-only affine projection into the exact final discrete-action layer."""

import argparse
import importlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import lstsq
import torch

from hpc_runs.first_hit_control.neural import RUNTIME_ROOT

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
fit = importlib.import_module("planner_distillation.fit")


def affine_projection(hidden, target, count):
    features = np.asarray(hidden, dtype=np.float64)
    if not np.isfinite(features).all() or len(target) != len(features):
        raise ValueError("Invalid training feature matrix")
    mean = features.mean(axis=0)
    centered = features - mean
    scale = centered.std(axis=0)
    active = (features.max(axis=0) != features.min(axis=0)) & (scale > 0)
    labels = np.eye(count)[target]
    rates = labels.mean(axis=0)
    coeff = np.zeros((features.shape[1], count))
    cond = np.finfo(np.float64).eps * max(features.shape)
    if active.any():
        z = centered[:, active] / scale[active]
        c, _, rank, singular = lstsq(
            z, labels - rates, cond=cond, lapack_driver="gelsd"
        )
        coeff[active] = c / scale[active, None]
        ideal = z @ c + rates
        condition = float(singular[0] / singular[rank - 1]) if rank else None
    else:
        rank, condition = 0, None
        ideal = np.broadcast_to(rates, labels.shape)
    bias = rates - mean @ coeff
    return (
        coeff,
        bias,
        ideal,
        dict(
            rows=len(features),
            features=features.shape[1],
            nonconstant=int(active.sum()),
            retained_rank=int(rank),
            relative_svd_cutoff=cond,
            retained_condition=condition,
            mean_squared_error=float(np.square(ideal - labels).mean()),
        ),
    )


@torch.no_grad()
def project(model, inputs, teacher, current):
    """Capture only the actual forward inputs to the original action layer. No alternate decoder path."""
    model.eval()
    linear = model.action_parameterization.distribution_linear
    preserved = {
        k: v.detach().clone()
        for k, v in model.state_dict().items()
        if k
        not in (
            "action_parameterization.distribution_linear.weight",
            "action_parameterization.distribution_linear.bias",
        )
    }
    goals = model.layout.goals
    mask = current[:, None] != np.arange(goals)
    hidden = []
    handle = linear.register_forward_pre_hook(
        lambda module, args: hidden.append(args[0].detach().cpu().numpy().copy())
    )
    try:
        for batch in inputs.split(128):
            fit.action_logits(model, batch)
    finally:
        handle.remove()
    features = np.concatenate(hidden).reshape(len(inputs), goals, -1)[mask]
    hidden.clear()
    coef, bias, oracle, report = affine_projection(
        features, teacher[mask], linear.out_features
    )
    linear.weight.copy_(torch.as_tensor(coef.T, dtype=linear.weight.dtype))
    linear.bias.copy_(torch.as_tensor(bias, dtype=linear.bias.dtype))
    # Certify representation and deployed precision using real forward passes on every training example.
    actual = torch.cat(
        [fit.action_logits(model, b) for b in inputs.split(128)]
    ).numpy()[mask]
    if not np.isfinite(actual).all() or not all(
        torch.equal(v, model.state_dict()[k]) for k, v in preserved.items()
    ):
        raise ValueError(
            "Non-finite affine head or unexpected modified donor parameters"
        )
    folded = features.astype(np.float64) @ coef + bias
    report.update(
        train_fold_max_abs_float64=float(np.max(np.abs(folded - oracle))),
        train_original_head_max_abs_float32=float(np.max(np.abs(actual - oracle))),
        float32_vs_oracle_action_disagreements=int(
            (actual.argmax(1) != oracle.argmax(1)).sum()
        ),
        train_float32_teacher_agreement=float(
            (actual.argmax(1) == teacher[mask]).mean()
        ),
        original_parameter_count_changed=int(
            linear.weight.numel() + linear.bias.numel()
        ),
        decoder_state_sha256=fit.state_digest(model.decoder),
    )
    return report


def grid(output):
    previous = json.loads((HERE.parent / "fit/grid.json").read_text())
    env = fit.finite_view(fit.load_environment(fit.ENVIRONMENT))
    config = fit.fixed_config()
    dec, action, _ = fit.original_classes()
    runs = []
    for seed in fit.SEEDS:
        raw = fit.GRID_ARCHIVE / f"reward_free_seed_{seed}.npz"
        archive = previous["seeds"][str(seed)]
        if fit.file_hash(raw) != archive["replay"]:
            raise ValueError("Grid imitation replay mismatch")
        with np.load(raw) as d:
            ca3 = torch.from_numpy(d["ca3"])
            current = ca3[:, :, 0].argmax(1).numpy()
            p, _ = fit.fit_transition(
                current, d["action"], d["successor_dg"].argmax(1), (16, 4, 16)
            )
        teacher = fit.solve_grid(p)
        torch.manual_seed(seed)
        model = fit.StationaryReadout(
            16, config, dec, action, fit.SETTINGS, action_count=4
        )
        prior = json.loads(
            (fit.GRID_ARCHIVE / f"seed_{seed}/projected/summary.json").read_text()
        )
        if fit.state_digest(model) != prior["initial_parameter_sha256"]:
            raise ValueError("Frozen grid initialization differs")
        fit_info = project(model, ca3, teacher[current], current)
        trials = fit.evaluate_readout(
            model, env, np.eye(16, dtype=np.float32), tuple(range(16)), config, seed
        )
        summary, orders = fit.summarize_trials(trials, env, config)
        if len(orders) != 3360 or summary["n_nontrivial_pairs"] != 240:
            raise ValueError("Incomplete grid panel")
        hits = sum(r["success"] for r in trials if r["route"] == "first_hit")
        prior = archive["final_layer"]
        passed = hits > prior["hits"] and summary["competing_first_contrast"] > max(
            0, prior["competing_first_contrast"]
        )
        runs.append(
            dict(
                seed=seed,
                passed_grid_screen=passed,
                fit=fit_info,
                hits=hits,
                summary=summary,
                previous_adam_final_hits=prior["hits"],
                previous_adam_final_first=prior["competing_first_contrast"],
                teacher_hits=archive["teacher_hits"],
                teacher_first=archive["teacher_first"],
                original_grid_replay_sha256=archive["replay"],
                final_state_sha256=fit.state_digest(model),
            )
        )
    result = dict(
        runs=runs,
        passed_grid_screen=all(r["passed_grid_screen"] for r in runs),
        design_sha256=fit.file_hash(HERE / "design.md"),
        source_sha256=fit.file_hash(__file__),
        previous_grid_sha256=fit.file_hash(HERE.parent / "fit/grid.json"),
    )
    fit.dump(output / "grid.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("grid", "native"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, default=RUNTIME_ROOT)
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stage == "grid":
        grid(args.output)
    else:
        from native import native

        native(args.replay, args.runtime, args.output)


if __name__ == "__main__":
    main()
