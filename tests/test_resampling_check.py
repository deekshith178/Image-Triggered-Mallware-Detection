"""
Upscaling check (app/ensemble/resampling.py) and its `unsupported_input` reason in the decision
policy: phase-score boundaries, degenerate images, what is and is not detected, the policy
threshold and switch, and how the check reaches the analysis response and /health.
"""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.ensemble import decision_policy as dp
from app.ensemble import fusion, resampling
from app.ensemble.fusion import EnsembleDetector
from app.ensemble.resampling import (LINEAR_X2, NEAREST_DUPLICATION, phase_score,
                                     resampling_evidence)
from tests.test_decision_policy import FULL, GOOD_PAYLOAD, fixed_branches  # noqa: F401
from tests.test_sequential_lsb import ETH, embed_sequential, textured_cover

T = dp.DEFAULT_RESAMPLING_THRESHOLD


def resize(arr, factor, resample, axes="both"):
    h, w = arr.shape[:2]
    size = (int(round(w * factor)) if axes in ("both", "x") else w,
            int(round(h * factor)) if axes in ("both", "y") else h)
    return np.asarray(Image.fromarray(arr).resize(size, resample))


NEAREST, BILINEAR = Image.Resampling.NEAREST, Image.Resampling.BILINEAR


# --- phase_score -------------------------------------------------------------------------------

def test_phase_score_of_nothing_is_zero():
    assert phase_score(np.zeros(0, bool), (2, 3)) == (0.0, None, None)
    assert phase_score(np.zeros(3, bool), (2,)) == (0.0, None, None)  # period must fit twice


def test_phase_score_needs_differences_at_some_phase():
    assert phase_score(np.zeros(100, bool), (2, 3, 4, 5))[0] == 0.0   # flat everywhere
    assert phase_score(np.ones(100, bool), (2, 3, 4, 5))[0] == 0.0    # busy everywhere


def test_phase_score_quiet_phase_with_smoothing():
    flags = np.tile([False, True], 10)          # 0 differences at phase 0, 10 at phase 1
    score, k, phase = phase_score(flags, (2,))
    assert (k, phase) == (2, 0) and score == pytest.approx(1 - 1 / 11)
    # the same pattern over more lines is stronger evidence
    assert phase_score(np.tile([False, True], 400), (2,))[0] == pytest.approx(1 - 1 / 401)


def test_phase_score_ignores_a_trailing_partial_period():
    flags = np.r_[np.tile([False, True], 10), [True]]  # extra element dropped for k = 2
    assert phase_score(flags, (2,))[0] == pytest.approx(1 - 1 / 11)


def test_phase_score_balanced_counts_score_zero():
    flags = np.tile([True, True, False, False], 25)   # 25 per phase at k = 2
    assert phase_score(flags, (2,))[0] == 0.0


# --- resampling_evidence ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def native():
    return textured_cover(256, 256)


def test_native_image_is_not_flagged(native):
    ev = resampling_evidence(native)
    assert ev["score"] < T and (ev["height"], ev["width"]) == (256, 256)
    assert set(ev["patterns"]) == {NEAREST_DUPLICATION, LINEAR_X2}


@pytest.mark.parametrize("factor", [2, 3, 4])
def test_nearest_integer_upscale_is_flagged(native, factor):
    ev = resampling_evidence(resize(native, factor, NEAREST))
    assert ev["score"] >= T and ev["pattern"] == NEAREST_DUPLICATION
    nd = ev["patterns"][NEAREST_DUPLICATION]
    assert nd["rows"]["score"] > 0.99 and nd["columns"]["score"] > 0.99


def test_nearest_x2_found_at_any_offset(native):
    up = resize(native, 2, NEAREST)
    assert resampling_evidence(up[1:, 1:])["score"] >= T     # odd crop shifts the phase


def test_bilinear_x2_is_flagged_as_linear(native):
    ev = resampling_evidence(resize(native, 2, BILINEAR))
    assert ev["score"] >= T and ev["pattern"] == LINEAR_X2


def test_upscaling_one_axis_only_is_not_flagged(native):
    # Both axes must show the pattern (documented limitation).
    ev = resampling_evidence(resize(native, 2, NEAREST, axes="x"))
    assert ev["patterns"][NEAREST_DUPLICATION]["columns"]["score"] > 0.99
    assert ev["score"] < T


@pytest.mark.parametrize("method", [Image.Resampling.BICUBIC, Image.Resampling.LANCZOS])
def test_bicubic_and_lanczos_are_not_detected(native, method):
    assert resampling_evidence(resize(native, 2, method))["score"] < T


def test_downscaling_is_not_flagged(native):
    assert resampling_evidence(resize(native, 0.5, BILINEAR))["score"] < T


def test_constant_image_scores_zero():
    ev = resampling_evidence(np.full((300, 300, 3), 77, np.uint8))
    assert ev["score"] == 0.0 and ev["pattern"] is None


@pytest.mark.parametrize("shape", [(1, 1, 3), (2, 2, 3), (3, 3, 3), (1, 500, 3), (4, 4, 1)])
def test_tiny_images_do_not_fail(shape):
    rng = np.random.default_rng(0)
    ev = resampling_evidence(rng.integers(0, 256, shape, dtype=np.uint8))
    assert ev["score"] == 0.0


def test_grayscale_and_rgba_arrays_are_accepted(native):
    gray = np.asarray(Image.fromarray(native).convert("L"))
    assert resampling_evidence(resize(gray, 2, NEAREST))["score"] >= T
    rgba = np.dstack([native, np.full(native.shape[:2], 255, np.uint8)])
    assert resampling_evidence(rgba)["score"] < T


@pytest.mark.parametrize("bad", [np.zeros((8, 8), np.float32), np.zeros((2, 2, 2, 2), np.uint8),
                                 np.zeros(5, np.uint8)])
def test_invalid_arrays_are_rejected(bad):
    with pytest.raises(ValueError):
        resampling_evidence(bad)


def test_flat_margins_do_not_raise_the_score(native):
    # Large identical regions (like the dataset's transparent margins) are identical at every
    # phase, so they must not look like duplication.
    framed = np.zeros((400, 400, 3), np.uint8)
    framed[72:328, 72:328] = native
    assert resampling_evidence(framed)["score"] < T


def test_short_payload_embedded_after_upscaling_weakens_only_its_lines(native):
    up = resize(native, 2, NEAREST)
    stego = embed_sequential(up, ETH)      # 45 bytes: the first ~150 pixels of row 0
    nd = resampling_evidence(stego)["patterns"][NEAREST_DUPLICATION]
    assert nd["rows"]["score"] > 0.99      # one row pair broken out of 255
    # the ~150 columns crossing the payload differ now, which pulls the column axis below the
    # threshold: such images are not flagged (the payload rule decides them instead)
    assert 0.5 < nd["columns"]["score"] < T


# --- Policy -------------------------------------------------------------------------------------

def decide(policy=None, score=0.99, pattern=NEAREST_DUPLICATION, confidence=0.1,
           payload=GOOD_PAYLOAD, image_size=FULL):
    r = None if score is False else {"score": score, "pattern": pattern}
    return dp.decide(policy or dp.DecisionPolicy(), confidence=confidence,
                     branch_scores={"classical": 0.0, "spatial_dl": 0.3, "jpeg_dl": None},
                     payload=payload, image_size=image_size, resampling=r)


def test_default_threshold_is_the_validated_value():
    assert 0 < T < 1
    assert dp.DecisionPolicy().resampling_threshold == T
    assert dp.DecisionPolicy().abstain_on_resampled_input is True


@pytest.mark.parametrize("score, flagged", [(T, True), (round(T - 0.0001, 4), False),
                                            (0.0, False), (0.9999, True)])
def test_threshold_is_inclusive(score, flagged):
    d = decide(score=score)
    assert d["input_checks"]["resampling"]["flagged"] is flagged
    assert d["verdict"] == ("UNCERTAIN" if flagged else "CLEAN")
    if flagged:
        assert d["uncertainty_reasons"] == ["unsupported_input"]
        reason = d["reasons"][0]
        assert reason["check"] == "resampling" and reason["blocking"] is True
        assert "nearest-neighbour upscaling" in reason["message"]
        assert reason["blocks"] == ["STEGO_DETECTED", "CLEAN"]


def test_flag_blocks_a_stego_band_verdict_too():
    assert decide(confidence=0.9)["verdict"] == "UNCERTAIN"


def test_linear_pattern_message():
    d = decide(pattern=LINEAR_X2)
    assert "bilinear x2" in d["reasons"][0]["message"]


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf"), "0.99", True])
def test_unusable_score_is_not_a_flag(bad):
    d = decide(score=bad)
    assert d["verdict"] == "CLEAN" and d["input_checks"]["resampling"]["checked"] is False


def test_not_computed_is_reported_as_unchecked():
    d = decide(score=False)
    rc = d["input_checks"]["resampling"]
    assert rc == {"enabled": True, "checked": False, "score": None, "pattern": None,
                  "threshold": T, "flagged": False}
    assert d["verdict"] == "CLEAN"


@pytest.mark.parametrize("policy", [dp.DecisionPolicy(abstain_on_resampled_input=False),
                                    dp.DecisionPolicy(abstain_on_unsupported_input=False)])
def test_the_check_can_be_switched_off(policy):
    d = decide(policy)
    assert d["verdict"] == "CLEAN" and d["input_checks"]["resampling"]["enabled"] is False
    assert d["input_checks"]["resampling"]["flagged"] is False


def test_legacy_policy_ignores_the_check():
    assert decide(dp.legacy_policy())["verdict"] == "CLEAN"


def test_payload_rule_still_fires_with_a_caution():
    d = decide(payload={"applicable": True, "evidence": 30.0})
    assert d["verdict"] == "STEGO_DETECTED" and d["rule"] == "payload_override"
    assert [r["code"] for r in d["reasons"] if not r["blocking"]] == ["unsupported_input"]


def test_small_and_upscaled_report_both_reasons():
    d = decide(image_size={"height": 128, "width": 128})
    assert [r.get("check") for r in d["reasons"]] == [None, "resampling"]


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5, float("nan"), True, "0.5"])
def test_invalid_resampling_threshold_is_rejected(bad):
    with pytest.raises(ValueError):
        dp.DecisionPolicy(resampling_threshold=bad)


def test_policy_files_without_the_new_fields_get_the_defaults():
    old = {k: v for k, v in dp.DecisionPolicy().to_dict().items()
           if k not in ("abstain_on_resampled_input", "resampling_threshold")}
    p = dp.DecisionPolicy.from_dict(old)
    assert p.abstain_on_resampled_input is True and p.resampling_threshold == T
    off = dp.DecisionPolicy.from_dict({**old, "abstain_on_resampled_input": False})
    assert dp.DecisionPolicy.from_dict(off.to_dict()) == off


# --- Through the detector and the API -----------------------------------------------------------

def test_analyze_abstains_on_an_upscaled_image(fixed_branches):
    fixed_branches(spatial_score=0.1)
    res = EnsembleDetector().analyze(resize(textured_cover(128, 128), 2, NEAREST), "up_x2")
    d = res["decision"]
    assert res["verdict"] == "UNCERTAIN" and d["uncertainty_reasons"] == ["unsupported_input"]
    assert d["input_checks"]["resampling"]["flagged"] is True
    assert d["input_checks"]["resampling"]["pattern"] == NEAREST_DUPLICATION
    assert d["legacy"]["verdict"] == "CLEAN" and d["legacy"]["differs"] is True


def test_analyze_native_image_is_unaffected(fixed_branches):
    fixed_branches(spatial_score=0.1)
    res = EnsembleDetector().analyze(textured_cover(256, 256), "native")
    assert res["verdict"] == "CLEAN"
    rc = res["decision"]["input_checks"]["resampling"]
    assert rc["checked"] is True and rc["flagged"] is False


def test_analyze_skips_the_check_when_switched_off(fixed_branches, monkeypatch):
    fixed_branches(spatial_score=0.1)
    monkeypatch.setattr(fusion, "resampling_evidence",
                        lambda rgb: pytest.fail("check ran although switched off"))
    det = EnsembleDetector(decision_policy=dp.DecisionPolicy(abstain_on_resampled_input=False))
    res = det.analyze(resize(textured_cover(128, 128), 2, NEAREST), "up_off")
    assert res["verdict"] == "CLEAN"
    assert res["decision"]["input_checks"]["resampling"]["enabled"] is False


def test_a_failing_check_warns_and_does_not_block(fixed_branches, monkeypatch):
    fixed_branches(spatial_score=0.1)

    def boom(rgb):
        raise MemoryError("too big")
    monkeypatch.setattr(fusion, "resampling_evidence", boom)
    res = EnsembleDetector().analyze(textured_cover(256, 256), "up_fail")
    assert res["verdict"] == "CLEAN"
    assert res["decision"]["input_checks"]["resampling"]["checked"] is False
    assert any("Upscaling check failed (too big)" in w for w in res["warnings"])


def test_health_reports_the_upscaling_check():
    from app.main import app
    state = TestClient(app).get("/health").json()["decision_policy"]
    assert state["upscaling_check"] == {"enabled": True, "threshold": T}


def test_module_has_no_file_level_inputs():
    # The check sees only the pixel array; nothing about mode, alpha or metadata.
    import inspect
    src = inspect.getsource(resampling)
    for word in ("Image.open", ".info", "getexif", "os.path"):
        assert word not in src
