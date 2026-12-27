"""This package holds code, measured numbers and six pictures: no weights, no scans, no maps, no local paths, no email addresses.

`problems(folder)` looks at every file. `python tests/test_public.py [folder]` prints what it finds."""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = {".py", ".md", ".json", ".jsonl", ".txt", ".patch", "LICENSE", ".gitignore"}
PICTURES = {"figures/v5_maps.png", "figures/v5_profile.png", "figures/example_letters.png", "figures/ink9_maps.png", "figures/ink9_ap_change.png", "figures/manbp_maps.png"}
SKIP = {".git", "__pycache__", ".pytest_cache"}
MADE = re.compile(r"(\.?v?env|reader-v5|example_letters|\.cache|[^/]+\.partial)(/|$)|reader-v5\.pt$|[^/]+\.png$")  # made by the commands of the README, see .gitignore
LIMIT = 1_000_000
PRIVATE = re.compile(r"/home/[a-z]|/roo[t]/|/tm[p]/|/Users/[A-Za-z]|scratch" + r"pad|coordin" + r"ator|\b[Tt]rack [A-Z]\b|(?<![\w/:])[\w.+-]*\w@[\w-]+\.[A-Za-z]{2,}")


def problems(folder, made=False):
    """made=True: do not report the files that the commands of the README write into this folder"""
    bad = []
    for path in sorted(Path(folder).rglob("*")):
        name = path.relative_to(folder).as_posix()
        if set(path.relative_to(folder).parts) & SKIP or (made and MADE.match(name)):
            continue
        if path.is_symlink():
            bad.append(f"{name}: link")
        elif path.is_dir():
            if path.suffix == ".zarr":
                bad.append(f"{name}: zarr folder")
        elif path.stat().st_size > LIMIT:
            bad.append(f"{name}: larger than 1 MB")
        elif name not in PICTURES:
            if (path.suffix or path.name) not in TEXT:
                bad.append(f"{name}: this file type is not allowed")
                continue
            try:
                text = path.read_bytes().decode()
            except UnicodeDecodeError:
                bad.append(f"{name}: not a text file")
                continue
            if "\0" in text or re.search(r"[A-Za-z0-9+/=]{400,}", text):
                bad.append(f"{name}: looks like packed data")
            if found := PRIVATE.search(text):
                bad.append(f"{name}: private text: {found[0]}")
    return bad


def test_this_folder():
    if (ROOT / "make_public.py").exists():  # the working folder of the authors: look at the public copy
        assert not (ROOT / "public").exists() or problems(ROOT / "public") == []
    else:
        assert problems(ROOT, made=True) == []


def test_the_check_itself(tmp_path):
    (tmp_path / "ok.py").write_text("x = 1\n")
    assert problems(tmp_path) == []
    for name in ("m.bin", "m.xml", "m.pt", "m.pth", "m.onnx", "a.npy", "a.npz", "ct.png", "a.sh"):
        (tmp_path / name).write_bytes(b"abc")
    (tmp_path / "v.zarr").mkdir()
    (tmp_path / "big.jsonl").write_text("1,2,3\n" * 200000)
    (tmp_path / "packed.txt").write_text("QUJD" * 200)
    (tmp_path / "raw.txt").write_bytes(b"\xff\x00\x80")
    assert len(problems(tmp_path)) == 13
    for i, text in enumerate(("/home" + "/me/x", "/tmp" + "/somebody/x", "the scratch" + "pad", "me" + "@example.org", "the coordin" + "ator", "track" + " C")):
        (tmp_path / f"p{i}.md").write_text(text)
    assert len(problems(tmp_path)) == 19


if __name__ == "__main__":
    found = problems(sys.argv[1] if len(sys.argv) > 1 else ROOT)
    print("\n".join(found) or "nothing found")
    sys.exit(bool(found))
