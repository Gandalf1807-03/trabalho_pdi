import cv2, pytesseract, re

def detect_range(path = "Imagens/Corte/g3.png"):

    img = cv2.imread(path)
    h, w = img.shape[:2]

    strip = img[int(h * 0.9):, :]
    strip = cv2.resize(strip, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cfg = "--psm 11 -c tessedit_char_whitelist=0123456789."
    d = pytesseract.image_to_data(bw, config=cfg, output_type=pytesseract.Output.DICT)

    ticks = sorted(
        (d["left"][i], float(t))
        for i, t in enumerate(d["text"])
        if re.fullmatch(r"\d\.\d{3}", t.strip())
    )

    primeiro, ultimo = ticks[0][1], ticks[-1][1]
    return (primeiro, ultimo)