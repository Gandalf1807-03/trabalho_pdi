import cv2 as cv
import numpy as np

b = {
    'clean1': 'Imagens/Azul/blue1.png',
    'clean2': 'Imagens/Azul/blue2.png',
    'clean3': 'Imagens/Azul/blue3.png'
}

for name, path in b.items():
    img = cv.imread(path)

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    _, bin = cv.threshold(gray, 1, 255, cv.THRESH_BINARY)

    num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(bin, connectivity=8)

    #pega o índice do grupo mais largo, ignorando o fundo
    k = np.argmax(stats[1:, cv.CC_STAT_WIDTH]) + 1

    # apaga tudo que não é o sinal
    img[labels != k] = (0, 0, 0)

    cv.imwrite(f'Imagens/Limpa/{name}.png', img)