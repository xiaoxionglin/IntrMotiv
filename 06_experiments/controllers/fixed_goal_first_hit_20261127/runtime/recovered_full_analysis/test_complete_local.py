"""Exercise local publication, reserved-seed identity and ambiguous gzip basenames."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import complete_local as runner


def test_publication_is_atomic_and_revalidates_on_resume(tmp_path):
    target = tmp_path/'followups'/'stationary'
    inputs = {'retrieval':'123'}
    def fail(work):
        (work/'unfinished').write_text('draft')
        raise RuntimeError('interrupted')
    with pytest.raises(RuntimeError,match='interrupted'):
        runner.publish(target,inputs,fail)
    assert not target.exists()
    assert runner.publish(target,inputs,lambda work:(work/'summary').write_text('done')) == 'published'
    assert runner.publish(target,inputs,fail) == 'verified_existing'
    with pytest.raises(ValueError,match='changed'):
        runner.publish(target,{'retrieval':'456'},fail)
    (target/'summary').write_text('edited')
    with pytest.raises(ValueError,match='changed'):
        runner.publish(target,inputs,fail)


def test_reserved_seeds_bind_only_to_actual_issued_starts_and_preserve_overlap():
    library = SimpleNamespace(starts=[(12,0),(13,0),(14,0)],
        outcomes=np.array([[['hit']],[['hit']],[['unissued']]]))
    rows = [dict(source=s,repeat=0,seed=41001) for s in (12,13)]
    assert runner.seed_map(rows,library) == {(12,0):41001,(13,0):41001}
    for broken in ([rows[0]], [*rows,rows[0]], [*rows,dict(source=8,repeat=0,seed=41005)]):
        with pytest.raises(ValueError,match='seed'):
            runner.seed_map(broken,library)


def test_printed_stages_and_shared_basename_provenance(tmp_path,monkeypatch,capsys):
    monkeypatch.setattr('sys.argv',['complete_local','--output',str(tmp_path/'unused'),'--print-only'])
    runner.main()
    assert not (tmp_path/'unused').exists()
    printed = capsys.readouterr().out
    for label in ('original','stationary','shared','prospective_frozen_lookup','16_landmark_plot'):
        assert label in printed
    # No fabricated scientific rows are scored. Only exercise serialization of the
    # source hash keys for two empty mocked tables with identical basenames.
    paths = [tmp_path/cohort/'fields'/'first_events.csv.gz' for cohort in ('original','stationary')]
    for i,p in enumerate(paths):
        p.parent.mkdir(parents=True)
        p.write_bytes(bytes([i]))
    monkeypatch.setattr(runner.route_choice,'read_events',lambda p: {})
    assert runner.route_choice.analyze(*paths)['inputs'] == {
        cohort:runner.cue.digest(p) for cohort,p in zip(('original','stationary'),paths)}
