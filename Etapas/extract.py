import cv2 as cv
import functions as fn
import numpy as np
import matplotlib.pyplot as plt

from scipy.io import wavfile
from detect_range import detect_range

b = [cv.imread('Imagens/Limpa/clean1.png'),
     cv.imread('Imagens/Limpa/clean2.png'),
     cv.imread('Imagens/Limpa/clean3.png')]

fs = 5000

for i, img in enumerate(b):
     pos = fn.findAxis(img)  

     yaxis = fn.readSignal(img, pos)
     xaxis = np.linspace(0,len(yaxis),len(yaxis))

     plt.plot(xaxis, yaxis)
     plt.show()
     # print(yaxis)

     y = np.array(yaxis, dtype=float)

     idx = np.arange(len(y))
     ok = ~np.isnan(y)
     y = np.interp(idx, idx[ok], y[ok])

     init, end = detect_range()
     dur = end - init

     n_out = int(round(fs * dur))

     t_orig = np.linspace(0, dur, len(y))
     t_new = np.arange(n_out) / fs
     y_new = np.interp(t_new, t_orig,  y)

     y_new = y_new - y_new.mean()
     y_new = y_new / np.max(np.abs(y_new)) * 0.9
     data = (y_new * 32767).astype(np.int16)

     wavfile.write(f"Imagens/Audio/sinal{i+1}.wav", fs, data)