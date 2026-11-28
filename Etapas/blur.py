import cv2 as cv
import functions as fn
import numpy as np

signals = {
    'blur1':'Imagens/Corte/g1.png',
    'blur2':'Imagens/Corte/g2.png',
    'blur3':'Imagens/Corte/g3.png'
}

for name, path in signals.items():
    blue = cv.imread(path)
    blur = fn.gaussBlur(blue, 7, 1.22)
    cv.imwrite(f'Imagens/Blur/{name}.png', blur)
