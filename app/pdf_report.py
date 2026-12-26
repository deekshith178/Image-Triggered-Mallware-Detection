"""A one-page printable summary. No uploaded images or recovered content."""
import io
import threading
from textwrap import shorten

_lock = threading.Lock()


def render(report):
    with _lock:
        return _page(report)


def _page(report):
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    page = Figure(figsize=(8.27, 11.69), facecolor="white")
    ink, muted, green = "#11252b", "#465c63", "#006d50"

    def band(x, y, w, h, color):
        page.add_artist(Rectangle((x, y), w, h, transform=page.transFigure,
                                  facecolor=color, edgecolor="none", zorder=0))

    def label(x, y, value, size=10, color=ink, bold=False, align="left", mono=False):
        text = " ".join(str(value).split())
        page.text(x, y, text, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                  ha=align, va="center", parse_math=False, usetex=False,
                  family="DejaVu Sans Mono" if mono else "DejaVu Sans")

    result, source = report["result"], report["input"]
    verdict = result["verdict"]
    title, color = {"CLEAN": ("No steganography detected", green),
                    "STEGO_DETECTED": ("Potential hidden data detected", "#b13434")}.get(
                        verdict, ("Review required", "#955300"))
    band(0, .865, 1, .135, ink)
    label(.07, .951, "STEGO  /  SHIELD", 10, "#bef78a", True)
    label(.07, .906, "Image analysis report", 23, "white", True)
    label(.93, .95, "01   /   01", 9, "white", align="right")
    label(.93, .901, report["analysis_id"], 8, "white", align="right", mono=True)
    band(.07, .728, .86, .106, "#f1f6f4")
    band(.07, .728, .007, .106, color)
    label(.097, .8, title, 17, color, True)
    label(.097, .756, "Limited analysis" if result["degraded"] else "Analysis complete", 10)
    label(.9, .756, report["analysed_at_utc"], 9, muted, align="right")
    label(.07, .682, "01    SOURCE", 10, green, True)
    name = str(source.get("file_name") or "Image")
    label(.07, .642, name if len(name) <= 45 else name[:40]+"...", 11, bold=True)
    label(.07, .608, f"{source.get('detected_format')}    /    {source.get('width')} x {source.get('height')} px    /    {source.get('size_bytes')} bytes", 10, muted)
    label(.07, .574, "SHA-256   " + str(source.get("sha256", "-")), 8, muted, mono=True)
    label(.07, .516, "02    DETECTOR EVIDENCE", 10, green, True)
    for x, title in ((.07,"Detector"),(.61,"Status"),(.84,"Signal")):
        label(x,.476,title,9,muted,True)
    rows = report["detectors"]
    for i, row in enumerate(rows[:6]):
        y = .439 - i*.034
        band(.07,y+.017,.86,.001,"#dee6e2")
        label(.07,y,shorten(str(row.get("name") or row["branch"]),width=42,placeholder="..."),9)
        label(.61,y,str(row.get("status") or "-")[:19],9)
        value = row.get("score")
        label(.84,y,f"{value:.4f}" if isinstance(value,(float,int)) else "-",9,mono=True)
    label(.07,.226, "Full detector details are in the HTML and JSON reports.", 9, muted)
    label(.07,.178,"03    INTERPRETATION",10,green,True)
    label(.07,.139,"Signals are detector-specific. They are not probabilities of malicious activity.",10)
    label(.07,.111,"A clean result cannot rule out all hidden data. JPEGs require manual review.",10)
    band(.07,.073,.86,.001,"#b5c7bf")
    label(.07,.043,"STEGOSHIELD   /   Automated screening",8,muted,True)
    label(.93,.043,"Generated "+report["report_generated_at_utc"],8,muted,align="right")
    out = io.BytesIO()
    page.savefig(out, format="pdf", metadata={"Title": "StegoShield | Image analysis"})
    return out.getvalue()
