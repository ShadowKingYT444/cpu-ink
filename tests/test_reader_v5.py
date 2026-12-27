"""The V5 command against the author's own command, with random weights and small tiles (128 px; OpenVINO 2026.5.1 crashes on this
network at 64 and 96 px, the real tile is 384). Needs `pip install` of github.com/DomRusso2/reader-v5."""
import inspect
import json
import re

import numpy as np
import pytest

pytest.importorskip("reader_v5")
import cv2
import torch
import zarr

from cpu_ink import reader_v5 as v5
from cpu_ink.engine import cache_dir
from reader_v5 import cli, infer
from reader_v5.network import ReaderV5


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    patch = pytest.MonkeyPatch()
    folder = tmp_path_factory.mktemp("v5")
    patch.setattr(infer, "TILE", 128)
    patch.setenv("CPU_INK_CACHE", str(folder / "cache"))
    patch.setattr(v5, "RANGES_DIR", folder)
    torch.manual_seed(0)
    model = ReaderV5()
    checkpoint = folder / "reader-v5.pt"
    torch.save(dict(format="reader-v5", w_volumetric=model.w_volumetric, w_plain=model.w_plain, state_dict=model.state_dict()), checkpoint)
    del model
    grey = np.random.default_rng(0).integers(1, 255, (21, 16, 25), np.uint8)
    volume = np.stack([cv2.resize(layer, (200, 128), interpolation=cv2.INTER_CUBIC) for layer in grey])
    zarr.save_array(str(folder / "sheet.zarr"), volume)

    def arguments(name, *extra):
        return ["read-sv", "--sv", str(folder / "sheet.zarr"), "--ckpt", str(checkpoint), "--out", str(folder / name), "--direction", "forward", *extra]

    cli.main(arguments("author.png", "--device", "cpu"))
    yield folder, arguments
    patch.undo()


def read(path):
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(int)


@pytest.mark.parametrize("shape", [(1, 48, 8, 20, 24), (1, 48, 20, 24), (3, 48, 8, 20, 24), (3, 48, 20, 24)])
def test_other_form_of_the_normalisation_gives_the_same_values(shape):
    torch.manual_seed(0)
    norm, x = torch.nn.GroupNorm(16, 48), torch.randn(shape) * 3 + 2
    torch.nn.init.normal_(norm.weight)
    torch.nn.init.normal_(norm.bias)
    with torch.no_grad(), v5.other_forms():
        other = norm(x)
    assert torch.nn.GroupNorm.forward is not v5.norm_by_channel
    assert (other - norm(x)).abs().max() < 1e-4


def test_other_form_of_the_depth_pooling_gives_the_same_values():
    from reader_v5.network import DepthPool

    torch.manual_seed(0)
    pool, x = DepthPool(48), torch.randn(1, 48, 8, 20, 24)
    with torch.no_grad(), v5.other_forms():
        other = pool(x)
    assert DepthPool.forward is not v5.pool_by_channel
    with torch.no_grad():
        assert (other - pool(x)).abs().max() < 1e-4


def test_exact_mode_equals_the_author_and_leaves_no_state(setup):
    folder, arguments = setup
    v5.main(["--mode", "exact", "--threads", "2", *arguments("exact.png")])
    assert np.abs(read(folder / "exact.png") - read(folder / "author.png")).max() <= 1
    assert not (folder / "exact.png.partial").exists()


def test_interrupted_run_continues_to_the_same_map(setup, monkeypatch, capsys):
    folder, arguments = setup
    v5.main(["--mode", "exact", "--threads", "1", *arguments("whole.png")])
    replace, done = v5.os.replace, []

    def stop_after_one(source, target):
        if str(target).endswith(".npy") and len(done) == 1:
            raise KeyboardInterrupt
        done.append(target)
        replace(source, target)

    monkeypatch.setattr(v5.os, "replace", stop_after_one)
    with pytest.raises(KeyboardInterrupt):
        v5.main(["--mode", "exact", "--threads", "1", *arguments("resumed.png")])
    monkeypatch.undo()
    monkeypatch.setattr(infer, "TILE", 128)
    monkeypatch.setenv("CPU_INK_CACHE", str(folder / "cache"))
    v5.main(["--mode", "exact", "--threads", "1", *arguments("resumed.png")])
    text = capsys.readouterr().out
    assert "continuing:" in text and "1 tiles came from the interrupted run" in text
    assert (folder / "resumed.png").read_bytes() == (folder / "whole.png").read_bytes()


def test_fast_mode_is_int8_and_close(setup):
    import openvino as ov
    from cpu_ink.int8 import collect_ranges

    folder, arguments = setup
    with pytest.raises(SystemExit, match="exact"):
        v5.main(["--mode", "fast", *arguments("fast.png")])
    assert not (folder / "fast.png.partial").exists()
    graph = next(cache_dir().glob("*_128_fp32_*.xml"))
    tiles = [infer.normalise(np.random.default_rng(i).integers(1, 255, (21, 128, 128), np.uint8))[None, None] for i in range(4)]
    (folder / f"{graph.name.split('_')[0]}.json").write_text(json.dumps(collect_ranges(ov.Core().read_model(graph), tiles)))
    v5.main(["--mode", "fast", "--threads", "2", *arguments("fast.png")])
    difference = np.abs(read(folder / "fast.png") - read(folder / "author.png"))
    assert 0 < difference.max() and difference.mean() < 5


def test_damaged_tiles_files_of_the_user_and_ways_to_write_the_options(setup, capsys):
    folder, arguments = setup
    v5.main(["--mode", "exact", "--threads", "1", *arguments("whole.png")])
    names, replace = [], v5.os.replace
    patch = pytest.MonkeyPatch()
    patch.setattr(v5.os, "replace", lambda source, target: (names.append(target), replace(source, target)))
    v5.main(["--mode", "exact", "--threads", "1", *arguments("other.png")])
    patch.undo()
    assert not (folder / "other.png.partial").exists()
    state = folder / "damaged.png.partial"
    state.mkdir()
    (state / "mine.npy").write_text("a file of the user")
    for number, name in enumerate(n for n in names if str(n).endswith(".npy")):
        (state / name.name).write_bytes([b"", b"\x93NUMPY half", bytes(200)][number % 3])
    capsys.readouterr()
    options = arguments("damaged.png")
    options = options[:options.index("--out")] + options[options.index("--out") + 2:]
    v5.main(["--mode", "exact", "--threads", "1", *options, f"--out={folder / 'damaged.png'}", "--batch-size=1"])
    assert "continuing" not in capsys.readouterr().out
    assert (folder / "damaged.png").read_bytes() == (folder / "whole.png").read_bytes()
    assert [p.name for p in state.iterdir()] == ["mine.npy"]
    with pytest.raises(SystemExit) as stop:
        v5.main(["read-sv", "--help"])
    assert stop.value.code == 0 and "--direction" in capsys.readouterr().out


def test_own_options_can_stand_anywhere(monkeypatch):
    author = set(re.findall(r'"(--[a-z-]+)"', inspect.getsource(cli.main)))
    assert "--tifxyz" in author and not author & {"--mode", "--threads", "--streams", "--restart"}
    seen = []
    monkeypatch.setattr(cli, "main", seen.append)
    for order in (["--mode", "exact", "--threads", "2", "read-sv", "--sv", "a b.zarr", "--passes", "4"], ["read-sv", "--mode=exact", "--sv", "a b.zarr", "--passes", "4", "--threads", "2"],
                  ["read-sv", "--sv", "a b.zarr", "--restart", "--passes", "4", "--streams", "1", "--threads", "2"]):
        v5.main(order)
        assert seen.pop() == ["read-sv", "--batch-size", "1", "--sv", "a b.zarr", "--passes", "4", "--device", "cpu"]
