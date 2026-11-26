"""Check a frozen training checkpoint on CPU, or warm-start a compatible RSL-RL runner."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

CATALOG = json.loads(Path(__file__).with_name("catalog.json").read_text())


def require_digest(path, expected):
    with Path(path).open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Wrong artifact for this model: {Path(path).name}")


def load(name, path):
    spec = CATALOG[name]
    require_digest(path, spec["checkpoint_sha256"])
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["iter"] != spec["iteration"] or not state["optimizer_state_dict"]["state"]:
        raise ValueError("Unexpected iteration or missing optimizer state")
    for group, inputs, outputs in (("actor", spec["actor"], spec["actions"]), ("critic", spec["critic"], 1)):
        weights = state[group + "_state_dict"]
        if weights["mlp.0.weight"].shape[1] != inputs or weights["mlp.6.weight"].shape[0] != outputs:
            raise ValueError(f"Unexpected {group} dimensions")
        if not all(torch.isfinite(t).all() for t in weights.values()):
            raise ValueError(f"Non-finite {group} weights")
    return state


def warm_start(runner, name, path):
    """Call on a new runner configured for the named task and matching joint/observation order."""
    state = load(name, path)
    runner.alg.load(state, {"actor": True, "critic": True, "optimizer": False, "iteration": False}, strict=True)


def forward(weights, raw):
    x = (raw - weights["obs_normalizer._mean"]) / (weights["obs_normalizer._std"] + .01)
    for layer in (0, 2, 4, 6):
        x = torch.nn.functional.linear(x, weights[f"mlp.{layer}.weight"], weights[f"mlp.{layer}.bias"])
        if layer < 6:
            x = torch.nn.functional.elu(x)
    return x


def inspect(name, checkpoint, policy):
    import numpy as np
    import onnxruntime as ort

    state = load(name, checkpoint)
    require_digest(policy, CATALOG[name]["onnx_sha256"])
    session = ort.InferenceSession(str(policy), providers=["CPUExecutionProvider"])
    rng = torch.Generator().manual_seed(917)
    report = {"model": name, "iteration": state["iter"], "samples": 32}
    for group in ("actor", "critic"):
        w = state[group + "_state_dict"]
        observations = w["obs_normalizer._mean"] + .5 * w["obs_normalizer._std"] * torch.randn(
            (32, CATALOG[name][group]), generator=rng)
        params = [v.requires_grad_() for k, v in w.items() if k.startswith("mlp.")]
        result = forward(w, observations)
        grads = torch.autograd.grad(result.square().mean(), params)
        if not all(torch.isfinite(g).all() for g in grads) or not any(g.abs().max() > 0 for g in grads):
            raise ValueError(f"Invalid gradients for {group}")
        report[group + "_gradients"] = "finite, nonzero"
        if group == "actor":
            key = session.get_inputs()[0].name
            exported = np.concatenate([session.run(None, {key: row.numpy()[None]})[0] for row in observations])
            error = float(np.abs(result.detach().numpy() - exported).max())
            if not error < 1e-5:
                raise ValueError(f"Deployment outputs disagree: {error}")
            report["max_onnx_error"] = error
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=CATALOG)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("onnx", type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.model, args.checkpoint, args.onnx), indent=2))
