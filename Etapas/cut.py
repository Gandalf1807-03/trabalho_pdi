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
cv.imwrite('Imagens/Corte/gray.png', gray)

#binarização da imagem usando histograma
hist = cv.calcHist([gray], [0], None, [256], [0,256])

#pega o segundo maior valor
th = np.argsort(hist.ravel())[-2]

_, bin = cv.threshold(gray, th, 255, cv.THRESH_BINARY_INV)

cv.imwrite('Imagens/Corte/bin.png', bin)

#detecta retângulos dos gráficos
n, labels, stats, centroids =  cv.connectedComponentsWithStats(bin, connectivity=8)

ord = sorted(stats,key=lambda s:s[cv.CC_STAT_WIDTH], reverse=True)

for i in range(1, 4):
    x,y,w,h,area = ord[i]
    #recorta e salva
    cv.imwrite(f'Imagens/Corte/g{4-i}.png',images['img'][y:y+h][x:x+w])
    cv.waitKey(0)
