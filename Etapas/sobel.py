import cv2 as cv
import functions as fn
import numpy as np

signals = {
    'sobel1':'Imagens/Azul/blue1.png',
    'sobel2':'Imagens/Azul/blue2.png',
    'sobel3':'Imagens/Azul/blue3.png'
}

for name, path in signals.items():
    blue = cv.imread(path)
    sobel = fn.boardDetection(blue)
    sobel = np.clip(sobel, 0, 255).astype(np.uint8)
    cv.imwrite(f'Imagens/Bordas/{name}.png', sobel)
