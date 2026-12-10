"""
Static threat analysis of a payload recovered from an image.

Everything here is rule-based text inspection of bytes held in memory: the payload is
never executed, imported, rendered, written to disk or sent anywhere. Recovered payloads
from this project's dataset are real-world malware strings that antivirus software
detects (Windows Defender flagged files containing them, threat ID 2147718992), so no
payload text leaves this module, not even a preview: API responses are saved to disk by
the dashboard's download button and by reports. Only the content type, capabilities,
ATT&CK IDs, defanged indicators and lengths are returned (the SHA-256 comes from the
extractor).

Output vocabulary (never "safe"):
    content_type: powershell | javascript | html_javascript | crypto_address |
                  url_or_ip | text | binary_opaque
    risk_level:   high | medium | low   (a heuristic triage level, not a probability)
"""

import base64
import binascii
import io
import re
import zipfile
from typing import Optional

MAX_DEPTH = 4
ZIP_MAX_ENTRIES = 20
ZIP_MAX_ENTRY_BYTES = 2 * 1024 * 1024
ZIP_MAX_TOTAL_BYTES = 5 * 1024 * 1024
ZIP_MAX_RATIO = 200
MAX_INDICATORS = 20

SCOPE = ("static analysis of a sequential-LSB payload recovered from the image; the "
         "payload is never executed, and no network lookups are made")

# --- Content-type evidence ---------------------------------------------------------------

_I = re.IGNORECASE
HTML_TAG = re.compile(r"<\s*(html|head|body|script|iframe|input|div|form|meta|a\s|span|p\b|img|object|embed)", _I)
SCRIPT_TAG = re.compile(r"<\s*script\b", _I)
JS_TOKENS = [re.compile(p, _I) for p in (
    r"\bfunction\b", r"\b(var|let|const)\s+[\w$]+", r"\beval\s*\(", r"\bdocument\.", r"\bwindow\.",
    r"\bunescape\s*\(", r"fromCharCode", r"\bnew\s+ActiveXObject\b", r"\bWScript\.", r"=>",
    r"\.prototype\b", r"\breturn\b[^;]*;", r"\bthis\.", r"\bparseInt\s*\(")]
PS_TOKENS = [re.compile(p, _I) for p in (
    r"\$[a-z_{][\w{}:]*\s*=", r"\$env:", r"\[\s*(system\.|convert\]|char\]|type\]|string\]|io\.|text\.|runtime\.)",
    r"\bnew-object\b", r"\binvoke-[a-z]+\b", r"\biex\b", r"-bxor\b", r"-join\b", r"-split\b",
    r"::[a-z]+\(", r"&\s*\(?\s*['\"][a-z-]+['\"]", r"\bstart-process\b", r"\bset-(variable|item)\b",
    r"\bget-(variable|item|childitem|process)\b", r"\bpowershell(\.exe)?\b", r"\bfrombase64string\b",
    r"\$\{[^}]+\}", r"`[a-z]", r"\bforeach\s*\(\s*\$", r"\[DllImport\(")]

URL_RE = re.compile(r"\b(?:https?|ftp)://[^\s'\"<>()]+", _I)
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
ETH_RE = re.compile(r"\b0x[0-9a-fA-F]{40}\b")

# --- Capabilities: (id, description, ATT&CK technique id, name, patterns) -----------------

CAPABILITIES = [
    ("download_and_transfer", "downloads a file or code from a remote location",
     "T1105", "Ingress Tool Transfer",
     [r"download(string|file|data)\b", r"\binvoke-webrequest\b", r"\biwr\b", r"\bnet\.webclient\b",
      r"\bstart-bitstransfer\b", r"\bxmlhttp", r"\bfetch\s*\(", r"\bwget\b", r"\bcurl\b"]),
    ("dynamic_code_execution", "builds code at run time and executes it",
     "T1059", "Command and Scripting Interpreter",
     [r"\biex\b", r"\binvoke-expression\b", r"\beval\s*\(", r"\bnew\s+function\s*\(",
      r"\bexecscript\b", r"\.invoke\s*\(", r"\bscriptblock\]::create\b"]),
    ("obfuscation", "encodes or scrambles its own text to hinder analysis",
     "T1027", "Obfuscated Files or Information",
     [r"frombase64string", r"-bxor\b", r"fromcharcode", r"\bunescape\s*\(", r"\batob\s*\(",
      r"\[char\]\s*\d", r"(%[0-9a-f]{2}){8,}", r"(\\x[0-9a-f]{2}){8,}", r"-enc(odedcommand)?\b"]),
    ("memory_code_injection", "allocates executable memory or starts code in a thread",
     "T1055", "Process Injection",
     [r"\bvirtualalloc\b", r"\bvirtualprotect\b", r"\bcreatethread\b", r"\bwriteprocessmemory\b",
      r"\bcreateremotethread\b", r"marshal\]::copy", r"\bkernel32(\.dll)?\b"]),
    ("persistence", "registers itself to run again (Run key, scheduled task, startup folder)",
     "T1547.001", "Registry Run Keys / Startup Folder",
     [r"currentversion\\\\?run\b", r"\bschtasks\b", r"\bregister-scheduledtask\b",
      r"\\startup\\", r"\bnew-itemproperty\b.*\\run\b"]),
    ("defense_evasion", "tries to disable security tooling or hide its window",
     "T1562.001", "Impair Defenses: Disable or Modify Tools",
     [r"\bset-mppreference\b", r"\bamsi(utils|initfailed)?\b", r"executionpolicy\s+bypass",
      r"-w(indowstyle)?\s+hidden\b", r"-nop(rofile)?\b"]),
    ("hidden_iframe", "injects an invisible frame (drive-by redirection)",
     "T1189", "Drive-by Compromise",
     [r"<\s*iframe[^>]*(width\s*=\s*['\"]?0|height\s*=\s*['\"]?0|display\s*:\s*none|visibility\s*:\s*hidden)"]),
    ("windows_script_host", "uses Windows Script Host / ActiveX to run commands",
     "T1059.005", "Command and Scripting Interpreter: Visual Basic / WSH",
     [r"\bactivexobject\b", r"\bwscript\.shell\b", r"\bshell\.application\b"]),
]
_CAP_RE = [(cid, desc, tid, tname, [re.compile(p, _I) for p in pats])
           for cid, desc, tid, tname, pats in CAPABILITIES]

FAMILY_TECHNIQUE = {
    "powershell": ("T1059.001", "Command and Scripting Interpreter: PowerShell"),
    "javascript": ("T1059.007", "Command and Scripting Interpreter: JavaScript"),
    "html_javascript": ("T1059.007", "Command and Scripting Interpreter: JavaScript"),
}
STEGANOGRAPHY = ("T1027.003", "Obfuscated Files or Information: Steganography")

# Dataset family labels (data/processed manifests) for evaluation.
CONTENT_TO_DATASET_FAMILY = {"powershell": "powershell", "javascript": "js",
                             "html_javascript": "html_js", "crypto_address": "ethereum",
                             "url_or_ip": "url_ip"}


# --- Helpers ------------------------------------------------------------------------------

def defang(value: str) -> str:
    """Make a URL / IP / domain non-clickable: hxxp://, [.] and [:]//."""
    v = re.sub(r"^http", "hxxp", value, flags=_I)
    v = re.sub(r"^ftp", "fxp", v, flags=_I)
    return v.replace(".", "[.]").replace("://", "[://]")


def _to_text(data: bytes) -> Optional[str]:
    """Decode bytes as text if they plausibly are text (UTF-16LE or 8-bit), else None."""
    if not data:
        return ""
    even = data[: len(data) // 2 * 2]
    for bom, codec, zeros in ((b"\xff\xfe", "utf-16-le", even[1::2]), (b"\xfe\xff", "utf-16-be", even[0::2])):
        if data[:2] == bom or (len(even) >= 4 and zeros.count(0) >= 0.95 * (len(even) // 2)):
            try:
                return even.decode(codec).lstrip("﻿")
            except UnicodeDecodeError:
                pass
    try:  # valid UTF-8 text, including non-ASCII comments or strings
        decoded = data.decode("utf-8")
        if sum(c.isprintable() or c in "\t\r\n" for c in decoded) >= 0.85 * len(decoded):
            return decoded
    except UnicodeDecodeError:
        pass
    printable = sum(32 <= b < 127 or b in (9, 10, 13) for b in data)
    if printable / len(data) < 0.85:
        return None
    return data.decode("utf-8", errors="replace")


def _maybe_base64(text: str) -> Optional[bytes]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 16 or len(compact) % 4 or not re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", compact):
        return None
    try:
        return base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        return None


def _maybe_hex(text: str) -> Optional[bytes]:
    compact = re.sub(r"\s+", "", text)
    if len(compact) < 16 or len(compact) % 2 or not re.fullmatch(r"[0-9a-fA-F]+", compact):
        return None
    return bytes.fromhex(compact)


def _zip_entries(data: bytes):
    """Yield (name, bytes) from an in-memory ZIP with bomb and size limits. Never extracts."""
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        total = 0
        for info in zf.infolist()[:ZIP_MAX_ENTRIES]:
            if info.is_dir() or info.flag_bits & 0x1:  # skip folders and encrypted entries
                continue
            if info.file_size > ZIP_MAX_ENTRY_BYTES:
                continue
            if info.compress_size and info.file_size / info.compress_size > ZIP_MAX_RATIO:
                continue
            total += info.file_size
            if total > ZIP_MAX_TOTAL_BYTES:
                break
            yield info.filename, zf.read(info)


def unwrap(data: bytes, depth: int = 0, layers=None):
    """
    Peel encodings (base64, hex, ZIP, UTF-16) until text is reached.

    Returns (text_or_None, layers) where layers lists the encodings removed, outermost
    first, e.g. ["hex", "zip:payload.ps1"].
    """
    layers = list(layers or [])
    if depth >= MAX_DEPTH:
        return _to_text(data), layers
    if data[:4] == b"PK\x03\x04":
        try:
            for name, inner in _zip_entries(data):
                text, inner_layers = unwrap(inner, depth + 1, layers + [f"zip:{name[:60]}"])
                if text:
                    return text, inner_layers
        except (zipfile.BadZipFile, RuntimeError, ValueError, OSError):
            pass
        return None, layers + ["zip:unreadable"]
    text = _to_text(data)
    if text is None:
        return None, layers
    for name, decoder in (("hex", _maybe_hex), ("base64", _maybe_base64)):
        decoded = decoder(text)
        if decoded is not None and (decoded[:4] == b"PK\x03\x04" or _to_text(decoded) is not None):
            return unwrap(decoded, depth + 1, layers + [name])
    if "\x00" in text:
        layers = layers + ["utf16"]
    return text, layers


def _indicators(text: str) -> dict:
    urls = list(dict.fromkeys(m.group(0).rstrip(".,;") for m in URL_RE.finditer(text)))
    domains = []
    for u in urls:
        host = re.sub(r"^[a-z]+://", "", u, flags=_I).split("/")[0].split(":")[0]
        if host and not IPV4_RE.fullmatch(host):
            domains.append(host.lower())
    ips = list(dict.fromkeys(IPV4_RE.findall(text)))
    eth = list(dict.fromkeys(ETH_RE.findall(text)))
    return {
        "urls": [defang(u) for u in urls[:MAX_INDICATORS]],
        "domains": [defang(d) for d in list(dict.fromkeys(domains))[:MAX_INDICATORS]],
        "ipv4": [defang(i) for i in ips[:MAX_INDICATORS]],
        "crypto_addresses": eth[:MAX_INDICATORS],
        "truncated": any(len(v) > MAX_INDICATORS for v in (urls, ips, eth)),
    }


def classify_content(text: str) -> tuple:
    """Return (content_type, evidence list)."""
    stripped = text.strip().strip("'\"").strip()
    lines = [l for l in stripped.splitlines() if l.strip()]
    if ETH_RE.fullmatch(stripped):
        return "crypto_address", ["entire payload is an Ethereum address"]
    js = sum(bool(p.search(text)) for p in JS_TOKENS)
    ps = sum(bool(p.search(text)) for p in PS_TOKENS)
    # An HTML document starts with markup or carries a <script> element; JavaScript that
    # merely writes HTML strings (document.write("<iframe ...")) stays JavaScript.
    if HTML_TAG.search(text) and (stripped.lstrip("﻿").startswith("<") or SCRIPT_TAG.search(text)):
        return "html_javascript", ["HTML markup", f"{js} JavaScript token types"]
    if ps >= 2 and ps >= js:
        return "powershell", [f"{ps} PowerShell token types", f"{js} JavaScript token types"]
    if js >= 2:
        return "javascript", [f"{js} JavaScript token types", f"{ps} PowerShell token types"]
    if len(lines) <= 3 and (URL_RE.search(stripped) or IPV4_RE.search(stripped)) and len(stripped) <= 2048:
        return "url_or_ip", ["short payload consisting of a URL or IP address"]
    # Weak evidence: PowerShell wins a tie (`function` is also a PowerShell keyword).
    if ps >= 1 and ps >= js:
        return "powershell", [f"{ps} PowerShell token type(s) (weak evidence)", f"{js} JavaScript"]
    if js >= 1:
        return "javascript", [f"{js} JavaScript token type(s) (weak evidence)", f"{ps} PowerShell"]
    return "text", ["no script or indicator pattern matched"]


def analyze_payload(data: bytes) -> dict:
    """Full static analysis of recovered payload bytes. Never executes anything."""
    text, layers = unwrap(data)
    if text is None:
        return {"content_type": "binary_opaque", "decoding_layers": layers,
                "evidence": ["bytes are not text after decoding (encrypted or compressed?)"],
                "capabilities": [], "indicators": _indicators(""),
                "attack_techniques": [{"id": STEGANOGRAPHY[0], "name": STEGANOGRAPHY[1],
                                       "basis": "data hidden in image pixels"}],
                "risk_level": "medium",
                "risk_basis": "hidden data is present but its content could not be read",
                "text_length": None}

    content_type, evidence = classify_content(text)
    caps, techniques = [], [{"id": STEGANOGRAPHY[0], "name": STEGANOGRAPHY[1],
                             "basis": "payload hidden in image pixels"}]
    if content_type in FAMILY_TECHNIQUE:
        tid, tname = FAMILY_TECHNIQUE[content_type]
        techniques.append({"id": tid, "name": tname, "basis": f"payload is {content_type}"})
    for cid, desc, tid, tname, patterns in _CAP_RE:
        hits = sum(bool(p.search(text)) for p in patterns)
        if hits:
            caps.append({"id": cid, "description": desc, "matched_patterns": hits,
                         "attack_id": tid})
            if not any(t["id"] == tid for t in techniques):
                techniques.append({"id": tid, "name": tname, "basis": f"capability: {cid}"})

    indicators = _indicators(text)
    cap_ids = {c["id"] for c in caps}
    severe = {"download_and_transfer", "memory_code_injection", "persistence", "defense_evasion",
              "hidden_iframe"}
    if content_type in ("powershell", "javascript", "html_javascript") and (
            cap_ids & severe or {"dynamic_code_execution", "obfuscation"} <= cap_ids):
        risk, basis = "high", "executable script with " + ", ".join(sorted(cap_ids & (severe | {
            "dynamic_code_execution", "obfuscation"})))
    elif content_type in ("powershell", "javascript", "html_javascript"):
        risk, basis = "medium", "executable script content hidden in an image"
    elif content_type == "url_or_ip":
        risk, basis = "medium", "hidden URL / IP address, a pattern used to pass command-and-control or download locations"
    elif content_type == "crypto_address":
        risk, basis = "medium", "hidden cryptocurrency address, a pattern used for clipper, ransom or stealer configuration"
    else:
        risk, basis = "low", "hidden text without script or indicator patterns (still hidden data)"
    if content_type == "url_or_ip":
        techniques.append({"id": "T1071.001", "name": "Application Layer Protocol: Web Protocols",
                           "basis": "possible command-and-control location (not verified)"})

    return {"content_type": content_type, "decoding_layers": layers, "evidence": evidence,
            "capabilities": caps, "indicators": indicators, "attack_techniques": techniques,
            "risk_level": risk, "risk_basis": basis,
            "text_length": len(text)}
