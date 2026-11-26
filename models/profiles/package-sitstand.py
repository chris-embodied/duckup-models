"""Build R17 SitStand deployment metadata from the frozen r3-s111 training settings."""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from training_yaml import read_training_config

cli = argparse.ArgumentParser()
cli.add_argument('candidate', type=Path)
cli.add_argument('motor_parameters', type=Path)
cli.add_argument('output', type=Path)
args = cli.parse_args()
inputs = {
    args.candidate/'policy.onnx': 'a1ad95cc3a141f71eb630151377a4f4ba8237124e310e6633eefb120c31bf10b',
    args.candidate/'env.yaml': 'b36dc22f59d535a6c918955c241acfb79ed472331b7df1e89ed326438168a9a2',
    args.candidate/'validation.json': '52c0f8b47a62c77ac8052f07ce2e070072b1b5393c8892335e9f976d68040d05',
    args.motor_parameters: 'ef2d51adfb1cc0831b9b02ca19aa9176fceecdf725148d084378d7d9a64afceb',
}
for path, expected in inputs.items():
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Frozen input differs: {path.name}')
env = read_training_config(args.candidate/'env.yaml')
robot = env['scene']['entities']['robot']
motor, = robot['articulation']['actuators']
order = ('left_hip_yaw left_hip_roll left_hip_pitch left_knee left_ankle neck_pitch head_pitch '
         'head_yaw head_roll right_hip_yaw right_hip_roll right_hip_pitch right_knee right_ankle').split()
joints = []
for name in order:
    angle, = [v for pattern,v in robot['init_state']['joint_pos'].items() if re.fullmatch(pattern,name)]
    joints.append({'name':name, 'home_rad':angle})
terms = env['observations']['actor']['terms']
assert list(terms) == ['base_ang_vel','projected_gravity','joint_pos','joint_vel','actions','command','head_command','body_command']
assert terms['body_command']['func']['callable'].endswith('.zero_command_padding') and terms['body_command']['params']['dim'] == 6
assert env['commands']['twist']['class_type']['callable'].endswith('.SitStandCommand') and env['commands']['twist']['ramp_s'] == 2
assert Path(motor['json_path']).name == args.motor_parameters.name and motor['kp_fw'] == 5
assert json.loads((args.candidate/'validation.json').read_text())['normalization_included']
task = 'Mjlab-SitStand-Flat-MicroDuck'
contract = dict(schema='microduck-deployment-contract/v1', task_adapter='hd1910-v1',
    task=task, slot='sitstand', input_dim=61, output_dim=14, obs_normalizer='baked_in_onnx',
    onnx_metadata={'joint_names':','.join(order)}, model={'joints':joints, 'actuators':[
        {'kp_fw':motor['kp_fw'],'parameter_file':{'sha256':inputs[args.motor_parameters]}}]},
    inference_action_scale={'value':1.,'baked_into_onnx':False}, action_ema_old_weight=0.,
    actions=env['actions'], observations={'terms':terms}, commands=env['commands'])
out=args.output
out.mkdir(exist_ok=True, parents=True)
shutil.copyfile(args.candidate/'policy.onnx',out/'policy.onnx')
manifest=dict(task=task,source='edge40_bc-s111 (r3)',onnx_sha256=inputs[args.candidate/'policy.onnx'],
              sources={p.name:d for p,d in inputs.items()})
for name, data in [('deployment-contract',contract),('manifest',manifest)]:
    (out/(name+'.json')).write_text(json.dumps(data,indent=2)+'\n')
