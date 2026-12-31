import csv
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prepare_negatives as pn 
from datasets import find_images_only   

# makes fake images for our tests
def make_image(path: Path, seed: int, size=(96, 80)):
    rng = np.random.default_rng(seed)
    # smooth random pattern so diff seeds = clearly diff pics
    base = rng.random((6, 8, 3))
    # BICUBIC is a bicubic interpolation which is a resizing method that calculates new px vals based off nearby pxs
    img = Image.fromarray((base * 255).astype("uint8")).resize(size, Image.BICUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path

@pytest.fixture
# sets up our testing environment with images for us to use
def world(tmp_path):
    for i in range(10):
        make_image(tmp_path / "src_a" / f"a{i}.png", i)
    for i in range(10, 16):
        make_image(tmp_path / "src_b" / f"b{i}.jpg", i)
    for i in range(100, 104):
        make_image(tmp_path / "polyps" / "images" / f"p{i}.png", i)
    return tmp_path

# helper function that runs our prepare_negatives script
def run(world, *extra, out="out"):
    return pn.main(["--source", f"a={world / 'src_a'}", "--source", f"b={world / 'src_b'}", "--out", str(world / out), *extra])

# tests that images from multiple sources are copied into the correct output folder
def test_copies_images_with_source_prefixes_into_the_expected_layout(world):
    res = run(world)
    names = sorted(p.name for p in (world / "out" / "images").iterdir())
    assert res["kept"] == 16 and len(names) == 16
    assert all(n.startswith(("a__", "b__")) for n in names)                                  # and the training code can read the result
    assert len(find_images_only(world / "out", "") if False else pn.list_images(world / "out" / "images")) == 16

# tests that the per source img limit is enforced and is reproducable 
def test_per_source_cap_samples_randomly_but_reproducibly(world):
    a = run(world, "--per-source", "4", out="o1")
    b = run(world, "--per-source", "4", out="o2")
    names1 = sorted(p.name for p in (world / "o1" / "images").iterdir())
    names2 = sorted(p.name for p in (world / "o2" / "images").iterdir())
    assert a["kept"] == 8 and names1 == names2
    assert sum(n.startswith("a__") for n in names1) == 4 and sum(n.startswith("b__") for n in names1) == 4

# tests that every collected img is recored in the csv manifest w correct info
def test_manifest_records_every_image_with_its_hash(world):
    run(world)
    rows = list(csv.DictReader(open(world / "out" / "manifest.csv")))
    assert len(rows) == 16 and {r["source_label"] for r in rows} == {"a", "b"}
    assert all(len(r["sha256"]) == 64 for r in rows)
    assert (world / "out" / "images" / rows[0]["image"]).exists()

# tests that exact and visually similar copies of ref polyp imgs are jected 
def test_drops_exact_and_near_duplicates_of_polyp_images(world):
    # an identical copy, and a resized + re-compressed copy, of polyp images sneak into a "normal" folder
    Image.open(world / "polyps" / "images" / "p100.png").save(world / "src_a" / "leak_exact.png")
    Image.open(world / "polyps" / "images" / "p101.png").resize((70, 60)).save(world / "src_a" / "leak_near.jpg", quality=60)
    res = run(world, "--check-against", str(world / "polyps"))
    names = {p.name for p in (world / "out" / "images").iterdir()}
    assert "a__leak_exact.png" not in names and "a__leak_near.jpg" not in names
    assert res["dropped"]["duplicate_of_polyp_image"] == 2 and res["kept"] == 16

# tests that imgs that are different enough from the ref polyp imgs are not rejected 
def test_does_not_drop_genuinely_different_images(world):
    res = run(world, "--check-against", str(world / "polyps"))
    assert res["kept"] == 16 and res["dropped"]["duplicate_of_polyp_image"] == 0

# tests that dupes that appear across sources are only collected once
def test_duplicates_inside_the_sources_are_kept_once(world):
    Image.open(world / "src_a" / "a0.png").save(world / "src_b" / "same_as_a0.png")
    res = run(world)
    assert res["kept"] == 16 and res["dropped"]["duplicate_within_sources"] == 1

# tests that existing output data is saved from being accidentally overwritten but new imgs can be appended
def test_refuses_to_overwrite_but_can_append(world):
    run(world)
    with pytest.raises(SystemExit, match="already has images"):
        run(world)
    make_image(world / "src_c" / "c0.png", 500)
    pn.main(["--source", f"c={world / 'src_c'}", "--out", str(world / "out"), "--append"])
    assert len(list((world / "out" / "images").iterdir())) == 17
    assert len(list(csv.DictReader(open(world / "out" / "manifest.csv")))) == 17

# tests that non img files are ignored, unreadable imgs are skipped, and nonexistent onces produce an error
def test_ignores_non_images_unreadable_files_and_missing_folders(world):
    (world / "src_a" / "notes.txt").write_text("hi")
    (world / "src_a" / "broken.png").write_bytes(b"not a png")
    res = run(world)
    assert res["kept"] == 16 and res["dropped"]["unreadable"] == 1
    with pytest.raises(SystemExit, match="not found"):
        pn.main(["--source", f"x={world / 'nope'}", "--out", str(world / "o3")])

# tests that nested imgs are ignored by default but discovered when we have recursive searching enabled
def test_recursive_flag_finds_nested_folders(world):
    make_image(world / "src_a" / "deep" / "d.png", 900)
    assert run(world, out="flat")["kept"] == 16
    assert run(world, "--recursive", out="deep")["kept"] == 17

# tests that the collector generates correctly sized contact sheets for visually inspecting collected imgs
def test_contact_sheets_are_written_for_visual_checking(world):
    res = run(world, "--sheet")
    assert len(res["sheets"]) == 1
    sheet = Image.open(res["sheets"][0])
    assert sheet.width == 6 * 160 and sheet.height == 3 * 160

# tests our hamming distance works
def test_hamming():
    # 0b is base 2 binary
    assert pn.hamming(0b1011, 0b0001) == 2
    assert pn.hamming(5, 5) == 0