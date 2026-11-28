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


# Dicionários para armazenar os resultados
binary = {}
freq = {}
images ={}

for name, path in images_path.items():
    image = cv.imread(path)
    images[name] = image

    if image is None:
        raise FileNotFoundError(f'Imagem não encontrada: {path}')

    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    _, binary[name] = cv.threshold(gray, 240, 255, cv.THRESH_BINARY_INV)

    freq[name] = fn.freqRow(binary[name], 255)

#encontra posição de corte
cut_pos = {}
n =  len(freq['img'])
for name, _ in images.items():
    m = len(freq[name])
    
    erros = [np.sum(np.abs(freq['img'][i:i+m] - freq[name]))
              for i in range(n - m + 1)]
    
    cut_pos[name] = np.argmin(erros)


g1 = images['img'][0:cut_pos['a']]
g2 = images['img'][cut_pos['a'] + len(freq['a']): cut_pos['b']]
g3 = images['img'][cut_pos['b'] + len(freq['b']): cut_pos['c']]

cv.imwrite('Imagens/Corte/g1.png', g1)
cv.imwrite('Imagens/Corte/g2.png', g2)
cv.imwrite('Imagens/Corte/g3.png', g3)
