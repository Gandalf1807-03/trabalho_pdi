import cv2 as cv
import functions as fn
import numpy as np
import matplotlib.pyplot as plt

b = [cv.imread('Imagens/Limpa/clean1.png'),
     cv.imread('Imagens/Limpa/clean2.png'),
     cv.imread('Imagens/Limpa/clean3.png')]

for i in range(len(b)):
     pos = fn.findAxis(b[i])  

     yaxis = fn.readSignal(b[i], pos)
     xaxis = np.linspace(0,len(yaxis),len(yaxis))

     plt.plot(xaxis, yaxis)
     plt.show()
     print(yaxis)

