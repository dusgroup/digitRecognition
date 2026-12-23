import argparse
from PIL import Image, ImageDraw, ImageFont

FONT_ASCII = r"C:\Windows\Fonts\consola.ttf"
FONT_CJK = r"C:\Windows\Fonts\msyh.ttc"


def wrap_lines(text, max_chars=110):
    out = []
    for line in text.replace("\t", "    ").splitlines():
        while len(line) > max_chars:
            out.append(line[:max_chars])
            line = line[max_chars:]
        out.append(line)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", default="PowerShell")
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-chars", type=int, default=112)
    ap.add_argument("--font-size", type=int, default=18)
    args = ap.parse_args()
    with open(args.inp, encoding="utf-8") as f:
        text = f.read().rstrip("\n")
    lines = wrap_lines(text, args.max_chars)
    font = ImageFont.truetype(FONT_CJK, args.font_size)
    line_h = int(args.font_size * 1.55)
    pad = 24
    width = max(900, max(font.getlength(l) for l in lines) + pad * 2 + 10)
    width = int(width)
    height = pad * 2 + line_h * (len(lines) + 1) + 36
    img = Image.new("RGB", (width, height), "#0c0c0c")
    d = ImageDraw.Draw(img)
    # title bar
    d.rectangle([0, 0, width, 36], fill="#2d2d2d")
    for i, color in enumerate(["#ff5f56", "#ffbd2e", "#27c93f"]):
        d.ellipse([14 + i * 22, 11, 26 + i * 22, 23], fill=color)
    d.text((90, 7), args.title, font=font, fill="#cccccc")
    y = 48
    for line in lines:
        d.text((pad, y), line, font=font, fill="#d4d4d4")
        y += line_h
    img.save(args.out)
    print("saved", args.out, img.size)


if __name__ == "__main__":
    main()
