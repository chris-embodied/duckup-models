"""Package the frozen actor for the R17 HD1910 walk adapter (Python 3 + PyYAML)."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from training_yaml import read_training_config

parser = argparse.ArgumentParser()
parser.add_argument('source', type=Path)
parser.add_argument('destination', type=Path)
args = parser.parse_args()
src, dest = args.source, args.destination
digests = {'policy.onnx': 'bcf763e49e46bfe35fffcde1d09ad0e5228d46cc87a4b5f40627f8bc566058be',
           'env.yaml': '27b6581eb341aaa1285c655db35ea7634b09a27c852dd4f42eb18e2dd2f12042',
           'policy-contract.json': '26fed340e3c040c1819ea2dac1cc04e477caaebe4b8862db059549d027d90e92',
           '1910_m6.json': 'ef2d51adfb1cc0831b9b02ca19aa9176fceecdf725148d084378d7d9a64afceb'}
for filename, expected in digests.items():
    if hashlib.sha256((src/filename).read_bytes()).hexdigest() != expected:
        raise ValueError('Frozen input differs: '+filename)
env = read_training_config(src/'env.yaml')
spec = json.loads((src/'policy-contract.json').read_text())
actor = spec['output']
task = 'Mjlab-VelStand-Rough-Backlash-MicroDuck'
terms = env['observations']['actor']['terms']
action = env['actions']['joint_pos']
actuator = env['scene']['entities']['robot']['articulation']['actuators'][0]
joints = [dict(name=n, home_rad=a) for n, a in zip(actor['joint_order'], actor['home_rad'], strict=True)]
scale = action['scale']
settings = dict(action_scale=scale, head_lowpass=1.0, legs_lowpass=1.0)
contract = dict(schema='microduck-deployment-contract/v1', task=task, slot='walk', role='walk',
                target_firmware={'version': '0.15.1'}, task_adapter='hd1910-official0151', control_hz=spec['control_hz'],
                input_dim=spec['input']['shape'][1], output_dim=actor['shape'][1],
                obs_normalizer='baked_in_onnx', onnx_metadata={'joint_names': ','.join(actor['joint_order'])},
                model={'joints': joints, 'actuators': [dict(kp_fw=actuator['kp_fw'], parameter_file={'sha256': digests['1910_m6.json']})]},
                actions={'joint_pos': action}, observations={'terms': terms}, commands=env['commands'],
                required_policy_settings=settings, action_filter=dict(enabled=False, head_alpha=1.0, legs_alpha=1.0, version=1,
                    control_hz=spec['control_hz'], stage='joint_position_target_after_home_and_scale',
                    reset='first_target_passthrough_per_environment', update='once_per_policy_step',
                    previous_action_observation='raw_policy_output', onnx='external_filter_not_baked_into_graph'))
dest.mkdir(parents=True, exist_ok=True)
shutil.copyfile(src/'policy.onnx', dest/'policy.onnx')
for name, value in [
    ('manifest', dict(task=task, onnx_sha256=digests['policy.onnx'], source='local yaw_turn_only-s54 iter400', sources=digests)),
    ('deployment-contract', contract),
    ('deployment-execution', dict(schema='microduck-runtime-execution/v1', model_sha256=digests['policy.onnx'],
                                  mode='uniform', **settings))]:
    (dest/(name+'.json')).write_text(json.dumps(value, indent=2)+'\n')
