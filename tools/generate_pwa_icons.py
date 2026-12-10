"""Generate PWA icons (PNG and SVG) for StegoShield."""
import os
from PIL import Image, ImageDraw

def generate():
    icons_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app", "static", "icons")
    os.makedirs(icons_dir, exist_ok=True)

    svg_content = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#0a1813"/>
      <stop offset="100%" stop-color="#163328"/>
    </linearGradient>
    <linearGradient id="shieldGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#10b981"/>
      <stop offset="100%" stop-color="#059669"/>
    </linearGradient>
  </defs>
  <rect width="512" height="512" rx="112" fill="url(#bg)"/>
  <path d="M256 72 L120 128 V248 C120 348 256 428 256 428 C256 428 392 348 392 248 V128 Z" fill="none" stroke="url(#shieldGrad)" stroke-width="28" stroke-linejoin="round"/>
  <path d="M190 250 L236 296 L324 196" fill="none" stroke="#34d399" stroke-width="28" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="256" cy="148" r="10" fill="#6ee7b7"/>
  <circle cx="330" cy="280" r="8" fill="#6ee7b7"/>
  <circle cx="180" cy="320" r="8" fill="#6ee7b7"/>
</svg>"""

    with open(os.path.join(icons_dir, "icon.svg"), "w", encoding="utf-8") as f:
        f.write(svg_content)

    def draw_icon(size, padding=0.0):
        img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        pad = int(size * padding)
        bg_box = [pad, pad, size - pad, size - pad]
        radius = int(size * 0.22) if padding == 0.0 else int(size * 0.28)
        draw.rounded_rectangle(bg_box, radius=radius, fill=(10, 24, 19, 255), outline=(22, 51, 40, 255), width=max(1, int(size * 0.02)))
        
        scale = (size - 2 * pad) / 512.0
        ox, oy = pad, pad
        
        def pt(x, y):
            return (ox + x * scale, oy + y * scale)
        
        shield_pts = [
            pt(256, 92), pt(140, 140), pt(140, 248),
            pt(256, 408),
            pt(372, 248), pt(372, 140)
        ]
        draw.polygon(shield_pts, fill=(16, 45, 35, 255), outline=(16, 185, 129, 255))
        
        chk_pts = [pt(200, 250), pt(240, 290), pt(316, 204)]
        draw.line(chk_pts, fill=(52, 211, 153, 255), width=max(2, int(size * 0.05)), joint="curve")
        
        r = max(2, int(size * 0.02))
        for (px, py) in [(256, 160), (320, 310), (190, 310)]:
            p = pt(px, py)
            draw.ellipse([p[0]-r, p[1]-r, p[0]+r, p[1]+r], fill=(110, 231, 183, 255))
        
        return img

    draw_icon(512, padding=0.0).save(os.path.join(icons_dir, "icon-512.png"), format="PNG")
    draw_icon(192, padding=0.0).save(os.path.join(icons_dir, "icon-192.png"), format="PNG")
    draw_icon(512, padding=0.15).save(os.path.join(icons_dir, "icon-maskable.png"), format="PNG")
    draw_icon(32, padding=0.0).save(os.path.join(icons_dir, "favicon.ico"), format="ICO")
    print(f"Generated icons in {icons_dir}")

if __name__ == "__main__":
    generate()
