"""
Classical Statistical Steganalysis Branch

Exposes Chi-Square attack, RS Analysis, and Sample Pair Analysis (SPA).
"""

from app.classical.chi_square import analyze_chi_square
from app.classical.rs_analysis import analyze_rs
from app.classical.sample_pair import analyze_spa


def analyze_classical(image_input) -> dict:
    """
    Run all three classical statistical detectors on an input image.
    
    Args:
        image_input: File path (str) or numpy ndarray (H, W) of grayscale pixel values.
        
    Returns:
        dict: {
            "chi_square": dict,
            "rs_analysis": dict,
            "sample_pair": dict,
            "any_flagged": bool,
            "consensus_verdict": str
        }
    """
    chi_res = analyze_chi_square(image_input)
    rs_res = analyze_rs(image_input)
    spa_res = analyze_spa(image_input)

    flag_count = sum([chi_res["flagged"], rs_res["flagged"], spa_res["flagged"]])
    any_flagged = bool(flag_count > 0)
    
    if flag_count >= 2:
        verdict = "STEGO_DETECTED"
    elif flag_count == 1:
        # SPA is sensitive to natural image texture correlations; if RS analysis confirms
        # no payload (< 0.02) and Chi-Square is clean, an uncorroborated SPA flag is texture noise.
        if spa_res["flagged"] and not rs_res["flagged"] and not chi_res["flagged"] and rs_res["estimated_payload"] < 0.02:
            verdict = "CLEAN"
            any_flagged = False
        else:
            verdict = "UNCERTAIN"
    else:
        verdict = "CLEAN"

    return {
        "chi_square": chi_res,
        "rs_analysis": rs_res,
        "sample_pair": spa_res,
        "any_flagged": any_flagged,
        "consensus_verdict": verdict
    }


__all__ = [
    "analyze_chi_square",
    "analyze_rs",
    "analyze_spa",
    "analyze_classical"
]
