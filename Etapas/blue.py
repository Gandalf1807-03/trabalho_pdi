import cv2 as cv
import functions as fn
import numpy as np

signals = {
    'blue1':'Imagens/Blur/blur1.png',
    'blue2':'Imagens/Blur/blur2.png',
    'blue3':'Imagens/Blur/blur3.png'
}

for name, path in signals.items():
    img = cv.imread(path)
    blue = fn.isolateBlue(img, lower=(120,50,50), upper=(120,255,255))
    cv.imwrite(f'Imagens/Azul/{name}.png', blue)
