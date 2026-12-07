"""Render the saved demo outputs (results/demo_backup/case*.txt) as terminal-style PNG screenshots,
as a backup in case the live demo fails. Run:  python demo_screenshots.py"""
import glob
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
BG, FG, DIMC = (24, 28, 36), (225, 228, 232), (140, 148, 160)
RED, GREEN, YELLOW = (255, 107, 107), (110, 220, 140), (250, 205, 90)


def color(line):
    if "ALERT" in line and ("VERDICT" in line or "ENSEMBLE" in line or line.strip().startswith(("plain", "adversarially"))):
        return RED if "missed" not in line else GREEN
    if "no alert" in line or line.rstrip().endswith("missed"):
        return GREEN
    if "DRIFT WARNING" in line or "compare with the host" in line:
        return YELLOW
    if line.strip().startswith(("GROUND TRUTH", "NOTE", "FEEDBACK", "copied", "Report", "ANALYST")):
        return DIMC
    return FG


for path in sorted(glob.glob("results/demo_backup/case*.txt")):
    lines = [l.rstrip("\n") for l in open(path) if l.strip()]
    f, fb = ImageFont.truetype(FONT, 20), ImageFont.truetype(BOLD, 20)
    w = max(f.getlength(l) for l in lines) + 60
    h = 30 * len(lines) + 70
    img = Image.new("RGB", (int(w), int(h)), BG)
    d = ImageDraw.Draw(img)
    for i, (x, col) in enumerate([(20, (255, 95, 86)), (45, (255, 189, 46)), (70, (39, 201, 63))]):
        d.ellipse([x, 12, x + 14, 26], fill=col)
    d.text((100, 9), "python demo.py  -  RAM Defenders memory-dump detector", font=f, fill=DIMC)
    y = 48
    for l in lines:
        is_title = l.strip()[:2].rstrip(".").isdigit() and not l.startswith("   ")
        d.text((30, y), l, font=fb if is_title else f, fill=color(l) if not is_title else (255, 255, 255))
        y += 30
    out = path.replace(".txt", ".png")
    img.save(out)
    print("saved", out, img.size)
