"""Estimate per-sample forward energy from real FP32 NISP-Former forwards."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from spikingjelly.clock_driven import neuron
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes

from .dataset import load_subject
from .model import build_model, frame_average, load_weights, reset


MAC_PJ = 4.6
AC_PJ = 0.9
MUL_PJ = 3.7
PJ_PER_MJ = 1e9


class NetworkCostCounter(TorchDispatchMode):
    """Count dense MACs and estimate ACs using each binary operand's sparsity."""

    def __init__(self):
        super().__init__()
        self.stack = []
        self.layers = defaultdict(Counter)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        op = str(func).split(".")[1]
        module = self.stack[-1] if self.stack else ""
        row = self.layers[module]
        macs, inputs = 0, ()
        if op in ("convolution", "_convolution"):
            x, weight = args[:2]
            macs = output.numel() * weight[0].numel()
            inputs = (x,)
        elif op in ("mm", "bmm", "addmm", "matmul"):
            left, right = args[1:3] if op == "addmm" else args[:2]
            macs = output.numel() * left.shape[-1]
            inputs = (left, right)
        if macs:
            row["dense_synaptic_MAC"] += macs
            forced_dense = module == "patch_embed.conv_layers.0.0" or "tau_generator" in module
            binary = None if forced_dense else next(
                (x for x in inputs if bool(((x == 0) | (x == 1)).all())), None)
            if binary is None:
                row["real_input_MAC"] += macs
            else:
                row["event_weighted_AC_estimate"] += macs * float(torch.count_nonzero(binary)) / binary.numel()
        if op in ("add", "sub", "mul", "div", "abs"):
            row[f"{op}_elements"] += output.numel()
        if op in ("gather", "index_select"):
            row[f"{op}_elements"] += output.numel()
        if op == "argmax":
            row["argmax_comparisons"] += args[0].numel() - output.numel()
            row["argmax_outputs"] += output.numel()
        if "max_pool" in op:
            row["max_pool_outputs"] += output[0].numel() if isinstance(output, tuple) else output.numel()
        if "batch_norm" in op or "layer_norm" in op:
            row["normalization_elements"] += output[0].numel() if isinstance(output, tuple) else output.numel()
        return output


def trace(model, bold, events):
    if bold.shape[0] != 1 or bold.dtype != torch.float32:
        raise ValueError("Energy tracing requires one FP32 sample per forward")
    model.eval()
    reset(model)
    counter = NetworkCostCounter()
    hooks = []
    spikes = torch.zeros((), dtype=torch.float64, device=bold.device)
    states = 0

    def post_hook(module, inputs, output):
        nonlocal states
        if isinstance(module, neuron.BaseNode) and isinstance(output, torch.Tensor):
            counter.layers[counter.stack[-1]]["neuron_state_updates"] += output.numel()
            states += output.numel()
            with _disable_current_modes():
                spikes.add_(output.sum())
        counter.stack.pop()

    for name, module in model.named_modules():
        hooks.append(module.register_forward_pre_hook(lambda m, a, tag=name: counter.stack.append(tag)))
        hooks.append(module.register_forward_hook(post_hook))
    try:
        with torch.no_grad(), counter:
            output = frame_average(model, bold, events)
        if counter.stack or not torch.isfinite(output).all():
            raise ValueError("Incomplete or nonfinite forward trace")
    finally:
        for hook in hooks:
            hook.remove()
        reset(model)
    return {"shape": list(bold.shape), "spike_rate": float(spikes) / states,
            "layer_costs": {name: dict(row) for name, row in counter.layers.items() if row}}


def count(rows, key):
    return sum(row.get(key, 0) for row in rows)


def gate_costs(scan):
    layers = scan["layer_costs"]
    steps = scan["shape"][1]
    pg = [layers[f"patch_embed.conv_layers.{i}.3"] for i in range(4)] + [layers["patch_embed.rpe_lif"]]
    # Each PG-LIF retains a membrane from the second frame onwards.
    pg_multiplies = sum(row["neuron_state_updates"] // steps * (steps - 1) for row in pg)
    aux_suffix = ".tau_generator_LIF"
    auxiliary = {name.removesuffix(aux_suffix): row for name, row in layers.items() if name.endswith(aux_suffix)}
    if len(auxiliary) != 40:
        raise ValueError("Expected five DP-LIF auxiliary states in each of the eight attention blocks")
    dp_multiplies = count(auxiliary.values(), "neuron_state_updates")
    dp_subtracts = dp_multiplies // steps * (steps - 1)
    # Fixed divisions by tau are charged as multiplications by its reciprocal.
    aux_multiplies = count(auxiliary.values(), "mul_elements") + count(auxiliary.values(), "div_elements")
    aux_adds = count(auxiliary.values(), "add_elements") + count(auxiliary.values(), "sub_elements")
    dp_projection = sum(layers[name + ".tau_generator"]["real_input_MAC"] for name in auxiliary)
    folded_bn_bias = dp_multiplies
    macs = count(layers.values(), "real_input_MAC")
    acs = count(layers.values(), "event_weighted_AC_estimate")
    mac_ac_mj = (MAC_PJ * macs + AC_PJ * acs) / PJ_PER_MJ
    pg_mj = MUL_PJ * pg_multiplies / PJ_PER_MJ
    dp_scalar_mj = (MUL_PJ * (dp_multiplies + aux_multiplies)
                    + AC_PJ * (dp_subtracts + aux_adds + folded_bn_bias)) / PJ_PER_MJ
    route = layers["patch_embed.adaptive_propagator"]
    return {
        "MAC": macs, "AC_estimate": acs, "spike_rate": scan["spike_rate"],
        "mac_ac_mJ_per_sample": mac_ac_mj,
        "total_with_gate_mJ_per_sample": mac_ac_mj + pg_mj + dp_scalar_mj,
        "pg_membrane_multiplies": pg_multiplies, "pg_membrane_mJ_per_sample": pg_mj,
        "dp_difference_subtracts": dp_subtracts, "dp_membrane_multiplies": dp_multiplies,
        "dp_aux_multiply_and_fixed_divide": aux_multiplies, "dp_aux_add_and_subtract": aux_adds,
        "dp_projection_bias_adds": folded_bn_bias, "dp_dense_projection_MAC": dp_projection,
        "dp_scalar_mJ_per_sample": dp_scalar_mj,
        "routing_index_reads": route["index_select_elements"],
        "pooling_index_reads": layers["patch_embed"]["gather_elements"],
        "pooling_outputs": count(layers.values(), "max_pool_outputs"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--subject-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--frames", type=int, choices=(12, 24, 48), default=48)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    model = build_model(device)
    load_weights(model, args.checkpoint)
    rows = []
    for folder in args.subject_dir:
        bold, prior = load_subject(folder)
        x = torch.from_numpy(np.array(bold[None, :args.frames], dtype=np.float32)).to(device)
        events = torch.from_numpy(np.array(prior[None, :args.frames], dtype=np.uint8)).to(device)
        scan = trace(model, x, events)
        rows.append({"subject": folder.name, **gate_costs(scan), "layer_costs": scan["layer_costs"]})
    result = {"n_samples": len(rows), "frames": args.frames, "spatial_shape": scan["shape"][-3:],
              "batch_size": 1, "precision": "FP32", "device": str(device),
              "cost_pJ": {"MAC": MAC_PJ, "AC": AC_PJ, "scalar_multiply": MUL_PJ, "scalar_add": AC_PJ},
              "mean": {key: mean(row[key] for row in rows)
                       for key in rows[0] if key not in ("subject", "layer_costs")},
              "samples": rows}
    report = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report)
        print(json.dumps({key: value for key, value in result.items() if key != "samples"}, indent=2))
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
