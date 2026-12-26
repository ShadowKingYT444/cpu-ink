"""Small tests with a random-weight model: no download, no scan data."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
import torch

sys.path.insert(0, str(Path(__file__).parents[1]))
VILLA_TESTS = Path(pytest.importorskip("vesuvius", reason="needs the vesuvius package of villa, installed from its source folder").__file__).parents[2] / "tests"
if not (VILLA_TESTS / "ink_detection" / "helpers.py").exists():
    pytest.skip("the tests of villa are not beside its package", allow_module_level=True)
sys.path.insert(0, str(VILLA_TESTS))

from cpu_ink import engine as engine_module  # noqa: E402
from cpu_ink.calibrate import main as calibrate  # noqa: E402
from cpu_ink.cli import main  # noqa: E402
from cpu_ink.int8 import CONV, apply_int8, collect_ranges, input_groups  # noqa: E402

DEPTH, SIDE = 3, 32


def write_volume(path, data):
    from vc_reader.reader import create_group

    group = create_group(path, overwrite=True, auth=None)
    group.create_array("0", shape=data.shape, chunks=(DEPTH + 2, 32, 32), dtype=np.uint8, cname="zstd", level=1, shuffle=0, fill_value=0)[:] = data


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from ink_detection.helpers import config_mapping
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model

    folder = tmp_path_factory.mktemp("cpu_ink")
    patch = pytest.MonkeyPatch()
    patch.setenv("CPU_INK_CACHE", str(folder / "cache"))
    checkpoints = []
    for seed in (0, 1):
        mapping = config_mapping("vesuvius_unet_3d_stem_2d", depth=DEPTH, side=SIDE)
        mapping["image_normalization"] = {"mode": "robust_mad", "percentile_lower": 1.0, "percentile_upper": 99.0}
        torch.manual_seed(seed)
        path = folder / f"model{seed}.pth"
        torch.save({"config": mapping, "model": make_model(InkConfig.from_mapping(mapping)).state_dict()}, path)
        checkpoints.append(path)
    data = np.random.default_rng(0).integers(1, 255, (DEPTH + 2, 90, 107), dtype=np.uint8)
    data[:, 32:64, 32:64] = 0
    data[:, :40, 80:] = 0
    write_volume(folder / "surface.zarr", data)
    yield folder, checkpoints
    patch.undo()


def villa(folder, checkpoint, name, *extra):
    from vesuvius.ink_detection.inference import infer

    out = folder / name
    infer.main([str(folder / "surface.zarr"), str(checkpoint), str(out), "--device", "cpu", "--no-compile", "--num-workers", "0", *extra])
    return tifffile.imread(out).astype(int)


@pytest.mark.parametrize("extra", [[], ["--direction", "reverse"], ["--roi", "10", "71", "5", "100"], ["--overlap", "0.25"],
                                   ["--layer-start", "0", "--layer-end", "3"]])
def test_exact_mode_equals_villa_within_one_level(setup, extra):
    folder, (checkpoint, _) = setup
    main([str(folder / "surface.zarr"), str(checkpoint), str(folder / "ours.tif"), "--mode", "exact", "--threads", "2", *extra])
    ours, reference = tifffile.imread(folder / "ours.tif").astype(int), villa(folder, checkpoint, "villa.tif", *extra)
    assert np.unique(reference).size > 10
    assert ours.shape == reference.shape and np.abs(ours - reference).max() <= 1
    assert not (folder / "ours.tif.partial").exists()


def test_ensemble_equals_villa_within_one_level(setup):
    folder, (first, second) = setup
    extra = ["--ensemble-checkpoint", str(second)]
    main([str(folder / "surface.zarr"), str(first), str(folder / "ours.tif"), "--mode", "exact", "--threads", "2", *extra])
    assert np.abs(tifffile.imread(folder / "ours.tif").astype(int) - villa(folder, first, "villa.tif", *extra)).max() <= 1


def interrupt(command, monkeypatch):
    """Runs the command and stops it in the third of 5 tile rows. Returns the list that counts the tile rows of later runs."""
    original, calls = engine_module.InkEngine.probabilities, []

    def failing(self, tiles):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return original(self, tiles)

    monkeypatch.setattr(engine_module.InkEngine, "probabilities", failing)
    with pytest.raises(KeyboardInterrupt):
        main(command)
    monkeypatch.setattr(engine_module.InkEngine, "probabilities", lambda self, tiles: calls.append(1) or original(self, tiles))
    calls.clear()
    return calls


def test_interrupted_run_resumes_to_the_same_map(setup, monkeypatch):
    folder, (checkpoint, _) = setup
    command = [str(folder / "surface.zarr"), str(checkpoint), str(folder / "resumed.tif"), "--mode", "exact", "--threads", "2"]
    main([*command[:2], str(folder / "whole.tif"), *command[3:]])
    calls = interrupt(command, monkeypatch)
    assert not (folder / "resumed.tif").exists()
    main(command)
    assert len(calls) == 3  # 2 of the 5 tile rows were already done
    assert np.array_equal(tifffile.imread(folder / "resumed.tif"), tifffile.imread(folder / "whole.tif"))


def test_old_rows_are_not_mixed_with_a_changed_volume(setup, monkeypatch):
    """The same path with other values: everything is read again."""
    folder, (checkpoint, _) = setup
    data = np.random.default_rng(1).integers(1, 255, (DEPTH + 2, 90, 107), dtype=np.uint8)
    write_volume(folder / "changing.zarr", data)
    command = [str(folder / "changing.zarr"), str(checkpoint), str(folder / "changed.tif"), "--mode", "exact", "--threads", "2"]
    calls = interrupt(command, monkeypatch)
    write_volume(folder / "changing.zarr", 255 - data)
    main(command)
    assert len(calls) == 5
    main([*command[:2], str(folder / "clean.tif"), *command[3:]])
    assert np.array_equal(tifffile.imread(folder / "changed.tif"), tifffile.imread(folder / "clean.tif"))


def test_old_rows_are_not_mixed_with_new_int8_ranges(setup, monkeypatch):
    folder, (checkpoint, _) = setup
    calibrate([str(checkpoint), str(folder / "surface.zarr"), "--tiles", "16", "--threads", "2"])
    command = [str(folder / "surface.zarr"), str(checkpoint), str(folder / "ranges.tif"), "--mode", "fast", "--threads", "2"]
    calls = interrupt(command, monkeypatch)
    calibrate([str(checkpoint), str(folder / "surface.zarr"), "--tiles", "20", "--threads", "2"])
    main(command)
    assert len(calls) == 5


def test_a_second_calibration_replaces_the_first(setup, capsys):
    folder, (_, checkpoint) = setup
    files = []
    for tiles in ("16", "20"):
        calibrate([str(checkpoint), str(folder / "surface.zarr"), "--tiles", tiles, "--threads", "2"])
        files.append(engine_module.ranges_path(engine_module.InkEngine(checkpoint, threads=1).key).read_text())
        assert f"measured on {tiles} tiles" in capsys.readouterr().out
    assert files[0] != files[1]
    engine_module.ranges_path(engine_module.InkEngine(checkpoint, threads=1).key).unlink()


def test_only_own_files_are_deleted(setup):
    folder, (checkpoint, _) = setup
    (folder / "kept.tif.partial").mkdir()
    (folder / "kept.tif.partial" / "mine.txt").write_text("a file of the user")
    main([str(folder / "surface.zarr"), str(checkpoint), str(folder / "kept.tif"), "--mode", "exact", "--threads", "2", "--restart"])
    assert [p.name for p in (folder / "kept.tif.partial").iterdir()] == ["mine.txt"]


def test_int8_quantizes_only_convolution_inputs(setup):
    import openvino as ov

    folder, (checkpoint, _) = setup
    engine = engine_module.InkEngine(checkpoint, threads=1)
    model = ov.Core().read_model(engine_module.graph_path(engine.key))
    model.reshape([1, 1, DEPTH, SIDE, SIDE])
    tiles = [np.random.default_rng(i).normal(size=(1, 1, DEPTH, SIDE, SIDE)).astype(np.float32) for i in range(4)]
    ranges = collect_ranges(model, tiles)
    assert ranges.keys() == input_groups(model).keys() and all(low <= 0 < high for low, high in ranges.values())
    quantized = apply_int8(model, ranges)
    for op in quantized.get_ordered_ops():
        if op.get_type_name() == "FakeQuantize":
            assert {t.get_node().get_type_name() for t in op.output(0).get_target_inputs()} <= {*CONV, "Concat"}
    with pytest.raises(ValueError, match="another architecture"):
        apply_int8(model, {"0": [-1.0, 1.0]})


def test_fast_mode_without_ranges_says_what_to_do(setup):
    folder, (_, checkpoint) = setup
    with pytest.raises(ValueError, match="cpu_ink.calibrate"):
        engine_module.InkEngine(checkpoint, mode="fast")
