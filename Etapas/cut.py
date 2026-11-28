import numpy as np
import cv2 as cv
import matplotlib.pyplot as plt
import functions as fn

# Imagens
images_path = {
    'img': 'Imagens/Entrada/Figure2.png',
    'a': 'Imagens/Entrada/a2.png',
    'b': 'Imagens/Entrada/b2.png',
    'c': 'Imagens/Entrada/c2.png'
}

images = {}

for name, path in images_path.items():
    images[name] = cv.imread(path)

gray = cv.cvtColor(images['img'], cv.COLOR_BGR2GRAY)

hist = cv.calcHist([gray], [0], None, [256], [0,256])

th = np.argsort(hist.ravel())[-2]

_, bin = cv.threshold(gray, th, 255, cv.THRESH_BINARY_INV)

n, labels, stats, centroids =  cv.connectedComponentsWithStats(bin, connectivity=8)

ord = sorted(stats,key=lambda s:s[cv.CC_STAT_WIDTH], reverse=True)

for i in range(1, 4):
    x,y,w,h,area = ord[i]
    cv.imwrite(f'Imagens/Corte/g{i}.png',images['img'][y:y+h][x:x+w])
    cv.waitKey(0)
