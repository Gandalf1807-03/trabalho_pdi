import cv2 as cv
import functions as fn
import numpy as np
import matplotlib.pyplot as plt

images = [cv.imread('Imagens/Limpa/clean1.png'),
     cv.imread('Imagens/Limpa/clean2.png'),
     cv.imread('Imagens/Limpa/clean3.png')]

for i in range(len(images)):
     pos = fn.findAxis(images[i])  

     signal = fn.readSignal(images[i], pos)
     
     if(i == 0):
          fn.saveAudio(f'Audio/normal.wav', signal)
     if(i == 1):
          fn.saveAudio(f'Audio/still.wav', signal)
     if(i == 2):
          fn.saveAudio(f'Audio/vsd.wav', signal)


