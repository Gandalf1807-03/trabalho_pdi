import cv2 as cv
import functions as fn
import numpy as np

images_path = {
    'g1': 'Imagens/Corte/g1.png',
    'g2': 'Imagens/Corte/g2.png',
    'g3': 'Imagens/Corte/g3.png'
}

for _,path in images_path.items():
    data = fn.detectRange(path)
    print(data['text'])
