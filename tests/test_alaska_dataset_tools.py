"""
tools/download_alaska_covers.py (no network: urlopen is replaced) and
tools/generate_jpeg_stego.py (needs the optional conseal + jpeglib packages).
"""

import csv
import importlib.util
import io
import json
import urllib.error

import numpy as np
import pytest
from PIL import Image

from tools import download_alaska_covers as dl

HAVE_CONSEAL = importlib.util.find_spec("conseal") is not None and importlib.util.find_spec("jpeglib") is not None
needs_conseal = pytest.mark.skipif(not HAVE_CONSEAL, reason="conseal / jpeglib not installed (dataset generation only)")


def gray_jpeg(seed=0, size=64, quality=75):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    img = np.clip(120 + 50 * np.sin(x / 5 + seed) * np.cos(y / 7) + rng.normal(0, 12, (size, size)), 0, 255)
    buf = io.BytesIO()
    Image.fromarray(img.astype(np.uint8), mode="L").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_sample_is_seeded_sorted_and_in_range():
    a, b = dl.sample_indices(50), dl.sample_indices(50)
    assert a == b == sorted(a) and len(set(a)) == 50 and 1 <= a[0] and a[-1] <= dl.MAX_INDEX


def test_check_jpeg():
    assert dl.check_jpeg(gray_jpeg(size=64), 64, "L") == ""
    assert "unexpected" in dl.check_jpeg(gray_jpeg(size=32), 64, "L")
    assert "undecodable" in dl.check_jpeg(b"<html>not found</html>", 64, "L")


def test_download_records_every_outcome(tmp_path, monkeypatch):
    served = {}

    def fake_urlopen(req, timeout=60):
        name = req.full_url.rsplit("/", 1)[1]
        index = int(name[:5])
        served[index] = served.get(index, 0) + 1
        if index % 4 == 1:
            raise urllib.error.HTTPError(req.full_url, 404, "missing", {}, None)
        if index % 4 == 2:
            return FakeResponse(b"garbage")
        return FakeResponse(gray_jpeg(index, size=64))

    monkeypatch.setattr(dl.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    monkeypatch.setattr(dl, "sample_indices", lambda count: [1, 2, 3, 4])
    out = tmp_path / "alaska"
    code = dl.main(["--count", "4", "--size", "64", "--workers", "2", "--out", str(out)])
    assert code == 1                                         # two of four failed
    rows = {int(r["index"]): r for r in csv.DictReader(open(out / "download_manifest.csv"))}
    assert rows[1]["status"] == "failed: http 404" and served[1] == 1      # no retries on 404
    assert rows[2]["status"].startswith("undecodable") and not (out / "covers" / "00002.jpg").exists()
    assert rows[3]["status"] == "downloaded" and len(rows[3]["sha256"]) == 64
    summary = json.loads((out / "download_summary.json").read_text())
    assert summary["ok"] == 2 and summary["licence"] == "CC BY-NC-ND 4.0"
    # A second run keeps verified files without fetching them again.
    served.clear()
    dl.main(["--count", "4", "--size", "64", "--workers", "1", "--out", str(out)])
    assert 3 not in served and 4 not in served
    assert {int(r["index"]): r["status"] for r in csv.DictReader(open(out / "download_manifest.csv"))}[3] == "present"


def test_too_many_connections_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="polite"):
        dl.main(["--workers", "9", "--out", str(tmp_path)])


@needs_conseal
def test_generate_stego_end_to_end(tmp_path):
    import jpeglib
    from tools import generate_jpeg_stego as gen
    covers = tmp_path / "covers"
    covers.mkdir()
    for i in range(2):
        (covers / f"{i + 1:05d}.jpg").write_bytes(gray_jpeg(i, size=128))
    assert gen.main(["--root", str(tmp_path), "--workers", "1"]) == 0
    summary = json.loads((tmp_path / "stego_summary.json").read_text())
    assert summary["nsF5"]["change_rate_median"] == pytest.approx(0.0794, abs=0.002)   # h(beta) = 0.4
    assert summary["nsF5"]["dc_changes_total"] == 0
    for m in gen.METHODS:
        assert summary[m]["ok"] == 2 and summary[m]["max_abs_change"] == 1
        stego = jpeglib.read_dct(str(tmp_path / "stego" / m / "00001.jpg"))
        cover = jpeglib.read_dct(str(covers / "00001.jpg"))
        assert np.array_equal(stego.qt, cover.qt)                       # same quantisation table
        assert np.count_nonzero(stego.Y != cover.Y) > 0
    first = (tmp_path / "stego" / "UERD" / "00002.jpg").read_bytes()
    (tmp_path / "stego" / "UERD" / "00002.jpg").unlink()
    gen.main(["--root", str(tmp_path), "--workers", "1", "--methods", "UERD"])
    assert (tmp_path / "stego" / "UERD" / "00002.jpg").read_bytes() == first     # seeded: identical
    rows = list(csv.DictReader(open(tmp_path / "stego_manifest.csv")))
    assert {r["status"] for r in rows} == {"written", "present"}


@needs_conseal
def test_generator_rejects_unknown_methods_and_color(tmp_path):
    from tools import generate_jpeg_stego as gen
    with pytest.raises(SystemExit, match="unknown methods"):
        gen.main(["--root", str(tmp_path), "--methods", "F5"])
    covers = tmp_path / "covers"
    covers.mkdir()
    buf = io.BytesIO()
    Image.fromarray(np.full((64, 64, 3), 100, np.uint8)).save(buf, format="JPEG")
    (covers / "00001.jpg").write_bytes(buf.getvalue())
    recs = gen.process_cover((str(covers / "00001.jpg"), str(tmp_path), 0.4, ("UERD",)))
    assert recs[0]["status"].startswith("cover error") and "grayscale" in recs[0]["status"]
