"""Qualify the exact student loader and its 256-row frozen fixture without creating a DMLab environment."""
import argparse, hashlib, importlib.util, json, sys
from pathlib import Path
from types import SimpleNamespace
import gymnasium as gym
import torch

def load(module_name, path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--student',type=Path,required=True)
    parser.add_argument('--replay',type=Path,required=True)
    args=parser.parse_args()
    root,student,replay=args.root.resolve(),args.student.resolve(),args.replay.resolve()
    # Invoke with the same compatibility binding/PYTHONPATH as the repaired runner.
    import hpc_runs.first_hit_control as package
    package.__path__.insert(0,str(student/'overlay'))
    from hpc_runs.first_hit_control import eligibility
    if not callable(getattr(eligibility,'validate_legacy_certificate',None)):
        raise ValueError('Active runtime binding is missing the stationary readout validator')
    worker=load('frozen_native_student_worker_for_qualification',student/'worker.py')
    fitted=json.loads((student/'native.json').read_text())
    weights=student/'decoder_and_final_layer.pt'
    expected='8554fd46fdf3354d57b6d00ff10482d874ad19e6e52f6dd8297a9a943e39f32c'
    if sha(weights)!=expected or fitted['students']['decoder_and_final_layer']['weights_sha256']!=expected:
        raise ValueError('Unverified student weights')
    snapshot=torch.load(replay/'decoder_state.pt',weights_only=True,map_location='cpu')
    cfg=SimpleNamespace(**snapshot['decoder_config'])
    Decoder=load('frozen_decoder_src',root/'sf_working_directories/IntrMotiv/dmlab/custom_decoder.py').MlpDecoderJit
    Head=load('frozen_head_src',root/'sample_factory/model/action_parameterization.py').ActionParameterizationDefault
    decoder=Decoder(cfg, snapshot['layout']['width'])
    if snapshot['action_count']!=5: raise ValueError('Unexpected number of native actions')
    action_space=gym.spaces.Discrete(snapshot['action_count'])
    head=Head(cfg,decoder.get_out_size(),action_space)
    actor=SimpleNamespace(decoder=decoder,action_parameterization=head,action_space=action_space)
    meta=json.loads((replay/'metadata.json').read_text())
    # This calls the exact deployed loader, including its parity test on scores and selected actions.
    model=worker.student(actor,replay,meta,fitted,root)
    import numpy as np
    with np.load(student/'parity.npz') as ref, torch.inference_mode():
        scores=model(torch.from_numpy(ref['cores']),torch.from_numpy(ref['commands'])).numpy()
        if scores.shape!=(256,5) or not np.allclose(scores,ref['logits'],atol=1e-5,rtol=1e-5) or not np.array_equal(scores.argmax(1),ref['logits'].argmax(1)):
            raise ValueError('Independent parity failure')
        print(json.dumps({'weight_sha256':expected,'parity_rows':len(scores),'max_abs_error':float(np.max(abs(scores-ref['logits']))),'all_argmax_match':True,'active_validator':eligibility.validate_legacy_certificate.__code__.co_filename},indent=2))
if __name__=='__main__': main()
