"""Prespecified two-decision replay comparison for the original projected five-action layer."""

import json
import numpy as np
import torch
from project import HERE, fit, project


def native(replay, runtime, output):
    grid_path = output / "grid.json"
    if not json.loads(grid_path.read_text())["passed_grid_screen"]:
        raise ValueError("Projected grid fit did not pass the prospective screen")
    if (output / "native.json").exists() or (output / "final_layer.pt").exists():
        raise FileExistsError(output)
    frozen = HERE.parents[1] / "randomized_native"
    planning = json.loads((frozen / "report.json").read_text())
    previous = json.loads((HERE.parent / "fit/native.json").read_text())
    meta = json.loads((replay / "metadata.json").read_text())
    inputs = {
        k: fit.file_hash(replay / k)
        for k in ("metadata.json", "replay.npz", "decoder_state.pt")
    }
    runtime_hashes = {k: fit.file_hash(runtime / k) for k in fit.RUNTIME_FILES}
    if (
        inputs != previous["inputs"]
        or runtime_hashes != previous["runtime_sha256"]
        or fit.file_hash(frozen / "policy.npz") != planning["policy_sha256"]
        or planning["policy_sha256"] != previous["teacher_sha256"]
    ):
        raise ValueError(
            "Native data, teacher or runtime differs from prior exact comparison"
        )
    with np.load(frozen / "policy.npz") as tables:
        teacher_table = tables["planned_action"]
    layout, expanded, actions = fit.certified_layout(meta)
    with np.load(replay / "replay.npz", allow_pickle=False) as d:
        ep, flag, done, a = [
            d[k] for k in ("episode_id", "random_action", "physical_done", "action")
        ]
        tr, ts = fit.episode_split(ep, 1 / 3, 99)
        train, test = tr[flag[tr]], ts[flag[ts]]
        if (
            len(train) != previous["train_rows"]
            or len(test) != previous["test_rows"]
            or np.unique(ep[test]).tolist() != previous["test_episodes"]
            or not np.array_equal(done[:-1], ep[1:] != ep[:-1])
        ):
            raise ValueError("Native split or episode boundaries changed")
        live = ~done[test]
        nxt = test + live.astype(int)
        if (nxt >= len(a)).any() or not np.array_equal(ep[nxt], ep[test]):
            raise ValueError("Live second action could not be identified")
        next_random = live & flag[nxt]
        if not d["successor_valid"][np.concatenate((test, nxt[next_random]))].all():
            raise ValueError("Missing required outcome")
        core = d["core"]
        train_core, test_core, next_core = [
            torch.from_numpy(core[r]) for r in (train, test, nxt)
        ]
        del core
        dg = d["successor_dg"]
        winner = np.where(dg.max(axis=1) > 0, dg.argmax(axis=1), layout.goals)
    c_train, s_train = fit.state_codes(train_core.numpy(), layout.goals, expanded)
    c, s_test = fit.state_codes(test_core.numpy(), layout.goals, expanded)
    c_next, s_next = fit.state_codes(next_core.numpy(), layout.goals, expanded)
    if not np.array_equal(c_next[live], winner[test][live]):
        raise ValueError("Live successor does not agree with next pre-action winner")
    source = torch.load(
        replay / "decoder_state.pt", weights_only=True, map_location="cpu"
    )
    snapshot = dict(
        source, eligibility=meta["eligibility"], fit_config={"horizon": 1}, gamma=0.99
    )

    def restore(path=None):
        m = fit.construct_stationary(snapshot, runtime)
        if path is not None:
            m.load_state_dict(
                torch.load(path, weights_only=True, map_location="cpu"), strict=True
            )
        else:
            m.decoder.load_state_dict(source["decoder_state_dict"], strict=True)
            m.action_parameterization.load_state_dict(
                source["action_head_state_dict"], strict=True
            )
        return m.eval()

    def terms(first, second):
        return fit.paired_terms(
            c,
            winner[test],
            np.where(next_random, winner[nxt], layout.goals),
            first,
            second,
            a[test],
            a[nxt],
            next_random,
            live,
            actions,
            meta["random_action_probability"],
        )

    teacher = terms(teacher_table[s_test], teacher_table[s_next])
    m = restore()
    stats = project(m, train_core, teacher_table[s_train], c_train)
    first = fit.predict(m, test_core)
    following = fit.predict(m, next_core)
    ours = terms(first, following)
    save = output / "final_layer.pt"
    torch.save(m.state_dict(), save)
    reloaded = restore(save)
    if not np.array_equal(
        fit.predict(reloaded, test_core), first
    ) or not np.array_equal(fit.predict(reloaded, next_core), following):
        raise ValueError("Saved canonical head changed held-out action decisions")
    controls = {"teacher": teacher}
    for name in fit.VARIANTS:
        path = HERE.parent / f"fit/{name}.pt"
        if fit.file_hash(path) != previous["students"][name]["weights_sha256"]:
            raise ValueError("Frozen earlier actor weights changed")
        actor = restore(path)
        controls[name] = terms(
            fit.predict(actor, test_core), fit.predict(actor, next_core)
        )
    draws = np.random.default_rng(311).integers(
        len(np.unique(ep[test])), size=(2000, len(np.unique(ep[test])))
    )
    outcomes = {}
    for endpoint in (
        "first",
        "incremental",
        "cumulative",
        "second_choice_given_first_target",
    ):
        result = fit.effects(ours[endpoint], ours["eligible"], ep[test], draws)
        comparisons = {}
        for name, control in controls.items():
            ref = fit.effects(control[endpoint], control["eligible"], ep[test], draws)
            if name == "teacher":
                baseline = json.loads(
                    (HERE.parents[1] / "two_action/results.json").read_text()
                )["policies"]["planned_action"][endpoint]
            else:
                baseline = previous["students"][name][endpoint]
            if not np.allclose(
                ref["per_goal"], baseline["per_goal"], rtol=0, atol=1e-12
            ):
                raise ValueError(
                    "Frozen comparator replay differs from prior per-goal scores"
                )
            diff = fit.effects(
                (
                    ours[endpoint][0] - ours[endpoint][1],
                    control[endpoint][0] - control[endpoint][1],
                ),
                ours["eligible"],
                ep[test],
                draws,
            )
            comparisons[name] = {
                k: diff[k]
                for k in ("delta", "interval", "per_goal", "per_goal_interval")
            }
        result["paired_difference_from"] = comparisons
        outcomes[endpoint] = result
    eligible = ours["eligible"]
    pairs = (
        eligible[:, :, None] & eligible[:, None, :] & ~np.eye(layout.goals, dtype=bool)
    )
    chosen_differ = first[:, :, None] != first[:, None, :]
    report = dict(
        eligible_command_pairs=int(pairs.sum()),
        paired_commands_with_different_projected_actions=int(
            (pairs & chosen_differ).sum()
        ),
        fit=stats,
        inputs=inputs,
        runtime_sha256=runtime_hashes,
        teacher_sha256=planning["policy_sha256"],
        linear_fit_sha256=fit.file_hash(HERE / "project.py"),
        analysis_sha256=fit.file_hash(__file__),
        design_sha256=fit.file_hash(HERE / "design.md"),
        grid_sha256=fit.file_hash(grid_path),
        original_imitations_sha256=fit.file_hash(HERE.parent / "fit/native.json"),
        projected_weights_sha256=fit.file_hash(save),
        train_origins=len(train),
        test_origins=len(test),
        test_episodes=previous["test_episodes"],
        per_goal_requests=ours["eligible"].sum(axis=0).tolist(),
        agreement=fit.agreement(first, teacher_table[s_test], c),
        outcomes=outcomes,
        original_float32_reload_same_actions=True,
    )
    fit.dump(output / "native.json", report)
