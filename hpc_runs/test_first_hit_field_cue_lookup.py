"""Component uncertainty must respect the same executed path for shared options."""
from hpc_runs.first_hit_control.field_cue_lookup import evaluate


def test_one_unknown_path_can_reach_only_one_requested_component():
    sources = [0]
    lookup = {"assignments": [dict(goal=g, component=c, route=c)
                              for g in range(16) for c in (1, 2)]}
    # Include also source 1, so every target has noninitial starts.
    sources.append(1)
    events = {(p, s, r, a, g): dict(outcome="hit", field_status="unmapped_bin")
              for p in ("source", "first_hit") for s in sources for r in range(3)
              for a in range(16) for g in range(16)}
    results = evaluate(lookup, events, sources)
    for row in results:
        assert row["rate_lower"] == 0
        assert row["rate_upper"] == (0.5 if row["mode"] == "identity" else 1)


def test_registered_toy_outcomes():
    from hpc_runs.first_hit_control.geomem_tasks import load_source_module, DEFAULT_GEOMEM
    from hpc_runs.first_hit_control.multifield_command import run
    module = load_source_module(DEFAULT_GEOMEM / "geomem-env/src/geomem_env/environment.py", "test_field_cue")
    result = run(module.clamped_lattice(7, 1), 8)
    assert result["observed_interior_state_actions"] == 20
    outcomes = result["outcomes"]
    assert [outcomes[k]["intended_hits"] / outcomes[k]["issued"] for k in
            ("identity", "context", "uninformative", "swapped")] == [.5, 1, .5, 0]
