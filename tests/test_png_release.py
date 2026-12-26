"""Guard the PNG evaluation metrics and provenance checks with fixture data."""
from unittest.mock import Mock

import pytest
from PIL import Image

from tools.evaluate_png_release import evaluate


def fixture_set(tmp_path):
    manifest = tmp_path / "manifest.csv"
    lines = ["path,source_id,label"]
    for n, label in enumerate(["clean", "clean", "stego", "stego"]):
        Image.new("RGB", (256, 256), (n, 0, 0)).save(tmp_path / f"{n}.png")
        lines.append(f"{n}.png,source{n % 2},{label}")
    manifest.write_text("\n".join(lines), encoding="utf-8")
    client = Mock()
    client.post.side_effect = [
        Mock(is_success=v != "ERROR", status_code=503 if v == "ERROR" else 200,
             json=Mock(return_value={"verdict": v}))
        for v in ("STEGO_DETECTED", "UNCERTAIN", "CLEAN", "ERROR")
    ]
    return client, manifest


def test_rates_and_error_counts(tmp_path):
    result = evaluate(*fixture_set(tmp_path), {"old"})["overall"]
    assert result["source_groups"] == 2
    assert result["false_stego_rate"] == result["false_clean_rate"] == 0.5
    assert result["clean_uncertain_rate"] == 0.5
    assert result["stego_uncertain_rate"] == 0
    assert result["errors"] == 1


def test_excludes_used_source(tmp_path):
    with pytest.raises(ValueError, match="previously used"):
        evaluate(*fixture_set(tmp_path), {"source0"})


def test_rejects_reencoded_duplicate(tmp_path):
    client, manifest = fixture_set(tmp_path)
    Image.new("RGB", (256, 256)).save(tmp_path / "1.png", compress_level=0)
    with pytest.raises(ValueError, match="duplicate pixels"):
        evaluate(client, manifest, {"old"})
