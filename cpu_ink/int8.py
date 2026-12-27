"""INT8 graph for the flat ink models, built directly on an FP32 OpenVINO model. No NNCF needed.

Only the inputs and weights of convolutions are quantized. Normalisation layers, activations, sums and pooling stay in FP32: they run in
FP32 anyway, so a quantizer there costs accuracy. A few cheap convolutions stay in FP32 as well, because they cause most of the error:
those that read raw CT (heavy-tailed values), those that read depth-pooled features, those that look only along the depth (the attention of Reader V5), and
those that give a logit or an offset.
"""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np

CONV = ("Convolution", "ConvolutionBackpropData")


def quantizable(model) -> list:
    """All convolutions in execution order, without the ones that stay in FP32 (see above)."""

    def reads_ct_or_gives_logit(conv) -> bool:
        first, second, *kernel = conv.input_value(1).get_shape()
        inputs, outputs = (first, second) if conv.get_type_name() == "ConvolutionBackpropData" else (second, first)
        return inputs == 1 or (outputs == 1 and len(kernel) == 2)

    def looks_along_depth(conv) -> bool:
        kernel = list(conv.input_value(1).get_shape()[2:])
        return len(kernel) == 3 and kernel[0] > 1 and kernel[1:] == [1, 1]

    def reads_pooled_depth(conv) -> bool:
        source = conv.input_value(0).get_node()
        return source.get_type_name() == "Concat" and any(
            i.get_source_output().get_node().get_type_name() in ("ReduceMax", "ReduceSum") for i in source.inputs()
        )

    stay = (reads_ct_or_gives_logit, looks_along_depth, reads_pooled_depth)
    return [op for op in model.get_ordered_ops() if op.get_type_name() in CONV and not any(rule(op) for rule in stay)]


def input_groups(model) -> dict[str, list]:
    """Map each activation tensor that must be quantized to the inputs that read it.

    A convolution behind a channel Concat gets one quantizer per Concat input, all with the same range, so that the Concat
    can run in INT8. Keys are stable names: "<convolution index>".
    """

    groups: dict[str, list] = {}
    for index, conv in enumerate(quantizable(model)):
        source = conv.input_value(0).get_node()
        is_concat = source.get_type_name() == "Concat" and len(source.output(0).get_target_inputs()) == 1
        groups[str(index)] = list(source.inputs()) if is_concat else [conv.input(0)]
    return groups


def collect_ranges(model, tiles: Iterable[np.ndarray], *, threads: int = 2) -> dict[str, list[float]]:
    """[low, high] for each group: mean over tiles of the smallest and the largest value. Uses CT only, never labels.

    Tiles are normalised [1,1,Z,Y,X] float32 arrays.
    """

    import openvino as ov
    import openvino.opset13 as ops

    probe = model.clone()
    groups = input_groups(probe)
    outputs = []
    for inputs in groups.values():
        for reduce in (ops.reduce_min, ops.reduce_max):
            ends = [reduce(i.get_source_output(), np.arange(len(i.get_partial_shape())), True) for i in inputs]
            ends = [ops.reshape(e, np.array([1], np.int64), False) for e in ends]
            outputs.append(ops.concat(ends, 0) if len(ends) > 1 else ends[0])
    probe = ov.Model([o.output(0) for o in outputs], probe.get_parameters(), "ranges")
    compiled = ov.Core().compile_model(probe, "CPU", {"INFERENCE_PRECISION_HINT": "f32", "INFERENCE_NUM_THREADS": threads})
    rows = []
    for tile in tiles:
        values = list(compiled(tile).values())
        rows.append([[float(low.min()), float(high.max())] for low, high in zip(values[::2], values[1::2])])
    if not rows:
        raise ValueError("calibration needs at least one tile")
    return dict(zip(groups, np.mean(rows, axis=0).tolist()))


def grid(low: float, high: float) -> tuple[np.float32, np.float32]:
    """Ends of a 256-step range that contains zero exactly.

    Most inputs come from LeakyReLU and are almost never negative. A symmetric range would waste half of the steps on them.
    """

    low, high = min(low, 0.0), max(high, 1e-6)
    below = round(-low / (high - low) * 255)
    step = max(high / (255 - below), -low / below if below else 0.0)
    return np.float32(-below * step), np.float32((255 - below) * step)


def apply_int8(model, ranges: Mapping[str, Sequence[float]]):
    """Return a copy of an FP32 model with INT8 quantizers on convolution inputs (one range each) and weights (per channel)."""

    import openvino.opset13 as ops

    model = model.clone()
    groups = input_groups(model)
    if set(groups) != set(ranges):
        raise ValueError(f"ranges are for another architecture: {len(ranges)} values for {len(groups)} convolutions")
    convolutions = quantizable(model)
    shared: dict[tuple, object] = {}
    for key, inputs in groups.items():
        low, high = grid(*ranges[key])
        for target in inputs:
            source = target.get_source_output()
            name = (source.get_node().get_friendly_name(), source.get_index(), float(low), float(high))
            if name not in shared:
                shared[name] = ops.fake_quantize(source, low, high, low, high, 256)
            target.replace_source_output(shared[name].output(0))
    for conv in convolutions:
        weight = conv.input_value(1).get_node()
        data = weight.get_data()
        channel = 1 if conv.get_type_name() == "ConvolutionBackpropData" else 0
        axes = tuple(a for a in range(data.ndim) if a != channel)
        high = np.maximum(np.abs(data).max(axis=axes, keepdims=True), 1e-8).astype(np.float32)
        conv.input(1).replace_source_output(ops.fake_quantize(weight.output(0), -high, high, -high, high, 255).output(0))
    model.validate_nodes_and_infer_types()
    return model
