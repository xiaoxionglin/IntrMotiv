"""Regression checks for independent episode boundaries, fold labels, and cue fallback."""
import numpy as np

from calibrate import entry_events, locate, recognition


def test_entry_timing_and_episode_reset():
    winners = np.array([[1,0],[0,0],[1,0],[0,1],[0,1],[1,0],[0,1]],dtype=bool)
    assert entry_events(winners,np.array([0,0,0,0,1,1,1])) == [
        (0,0,None),(3,1,0),(4,1,None),(5,0,1),(6,1,0)]


def test_train_only_components_and_fallback():
    components = np.zeros((19,19,2),int)
    components[:2,0,0] = [1,2]
    atlas = dict(occupancy=np.ones((19,19)),components=components,eligible=[True,False])
    # Even episodes see g=0 twice in component 1 after h=None, once in 2 after h=1.
    # Odd cases: known (0,1); unseen (0,2); no component; ineligible goal.
    pose = np.array([[150,150,0],[150,150,0],[250,150,0],[250,150,0],[250,150,0],[350,150,0],[150,150,0]])
    entries = [(0,0,None),(1,0,None),(2,0,1),(3,0,1),(4,0,2),(5,0,1),(6,1,0)]
    _, pairs, report = recognition(entries,pose,np.array([1,1,1,0,0,0,0],bool),atlas,2)
    assert report['counts']['all_odd_entries'] == 4
    assert report['counts']['evaluable'] == 2
    assert (report['counts']['goal_correct'],report['counts']['cue_correct']) == (0,1)
    assert report['counts']['unseen_cue_pair'] == 1
    assert report['coverage']['test'] == dict(mapped_component=2,outside_half_peak=1,ineligible_goal=1)
    assert len(pairs)==3
    assert locate((2000,2000,0),0,atlas)==('outside_half_peak',None)
    assert locate((2000.1,2000,0),0,atlas)==('out_of_bounds',None)
    atlas['occupancy'][0,0]=0
    assert locate((150,150,0),1,atlas)==('unmapped_bin',None)


def test_whole_panel_split_plumbing(tmp_path):
    import json
    from calibrate import analyze, file_hash
    n = 10001
    i=np.arange(n)
    dg=np.zeros((n,16),dtype=np.float32)
    dg[i,i//8 % 2]=1
    xyz=np.column_stack((150+100*(i//2 % 3),150+100*(i//3 % 3),np.zeros(n)))
    np.savez(tmp_path/'series.npz',pose=xyz,dg=dg,episode=i//1250)
    parity=dict(all_pass=True,post_input_hashes_equal=True,actor_before='same',actor_after='same',
                graph_before='same',graph_after='same',series_sha256=file_hash(tmp_path/'series.npz'))
    (tmp_path/'parity.json').write_text(json.dumps(parity))
    analyze(tmp_path,tmp_path/'outputs')
    result=json.loads((tmp_path/'outputs'/'summary.json').read_text())
    assert result['recognition']['counts']['evaluable']>0
    assert result['n_episodes']==9
    assert sum(result['recognition']['coverage']['test'].values())==result['recognition']['counts']['all_odd_entries']
