"""
Static analysis of payloads hidden in images (stegomalware triage).

`threat_analysis(pixels, is_jpeg)` recovers a sequential LSB payload when one is framed
from pixel (0, 0) and describes it: content type, decoding layers, capabilities with
MITRE ATT&CK technique IDs, defanged indicators of compromise, and a heuristic triage
level. It never executes, renders or persists the payload, never makes network lookups,
and never changes the detection verdict. It does not detect image-parser exploits.
"""

from app.threat.analyze import SCOPE, analyze_payload
from app.threat.extract import extract_lsb_payload

LIMITATIONS = [
    "Recovers only length-framed payloads written sequentially from pixel (0,0) in the LSB "
    "plane (the embedding used by this project's dataset); scattered, keyed or "
    "higher-bit-plane embeddings are not recovered.",
    "Encrypted or compressed payloads are reported as unreadable, not analysed.",
    "Content type, capabilities and triage level come from static text rules; they are not "
    "a malware verdict, and a 'low' level does not mean the image is safe.",
    "Indicators are extracted, not verified: no reputation or network lookups are made.",
    "Does not detect image-parser exploits (malformed files that attack a decoder).",
]


def threat_analysis(pixels, is_jpeg: bool = False) -> dict:
    """Build the `threat_analysis` response block. Raises only on invalid input arrays."""
    block = {"scope": SCOPE, "limitations": LIMITATIONS}
    if is_jpeg:
        block.update(payload_found=False, applicable=False,
                     reason="JPEG input: decoded pixel LSBs do not carry a spatial payload")
        return block
    extracted = extract_lsb_payload(pixels)
    block["applicable"] = True
    if not extracted["found"]:
        block.update(payload_found=False, reason=extracted["reason"],
                     note="No framed payload was recovered. This does not mean the image is "
                          "safe: other embeddings are not recovered (see limitations).")
        return block
    payload = extracted.pop("payload")
    block.update(payload_found=True, extraction=extracted, **analyze_payload(payload))
    return block
