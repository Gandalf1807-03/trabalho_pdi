import numpy as np
import cv2 as cv
import re
import pytesseract
from scipy.io import wavfile
import matplotlib.pyplot as plt

def correlation(h, coord: tuple[int, int], img):
    hy, hx = h.shape
    Fy, Fx = img.shape

    py, px = coord

    Ey = Fy + (hy - 1)
    Ex = Fx + (hx - 1)

    #construção da imagem extendida
    E = np.zeros((Ey, Ex), dtype=np.uint8)
    for i in range(0, Fy):
        for j in range(0, Fx):
            E[i + py][j + px] = img[i][j]

    #produto interno
    G = np.zeros((Fy, Fx))
    for i in range(Fy):
        for j in range(Fx):
            G[i][j] = np.sum(h*E[i:i+hy,j:j+hx])

    G = np.clip(G, 0, 255).astype(np.uint8) #converte para uint8 para exibir

    return G


def freqRow(img):
    ymax, xmax = img.shape
    #lista de frequências
    freq = [0]*ymax

    for y in range(ymax):

        row = img[y:y+1,0:xmax][0]

        count = 0
        #conta quantos pixels brancos tem na imagem
        for i in range(len(row)):

            if(row[i] == 255):
                count += 1

        freq[y] = count

    freq = np.array(freq)

    return freq


def isolateBlue(img, lower=(80,50,50), upper=(135,255,255)):
    #converte para hsv
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)

    mask = cv.inRange(hsv, lower, upper)

    img_blue = cv.bitwise_and(img, img, mask=mask)

    return img_blue

def gaussBlur(img, n, sig):
    #gera kernel
    k = cv.getGaussianKernel(n, sigma=sig)

    gauss = k @ k.T

    y, x = gauss.shape

    #aplica a transformação em cada canal e depois une todos
    blurred = np.stack([
        correlation(gauss, (y//2,x//2), img[:,:,c]) for c in range(3)],
        axis=2)

    return blurred


def findAxis(img):
     
     gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

     _,bin = cv.threshold(gray, 1, 255, cv.THRESH_BINARY)

     #perfil de linha
     f = freqRow(bin)

     #encontra posição do eixo
     axis = np.argmax(f)

     return axis

def readSignal(img, axis):
     
     gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

     ymax, xmax = gray.shape

     list = []

     for i in range(xmax):
          
          col = gray[0:ymax,i:i+1]

          entrou = False

          a = np.nan
          b = np.nan

          for j in range(len(col)):

               if(col[j] != 0 and (not entrou)):
                    entrou = True
                    a = j

               if(entrou and col[j] == 0):
                    b = j-1
                    break
                    
          list.append(axis - (a + b)//2)

     list = np.array(list)

     return list


def saveAudio(path, signal, duration=0.5, fs=5000):
    xp = np.flatnonzero(~np.isnan(signal))
    fp = signal[xp]
    x = np.linspace(xp[0],xp[-1],int(duration*fs))

    audio = np.interp(x,xp,fp)
    abs = np.abs(audio)
    audio = audio/np.max(abs)
    wavfile.write(path, fs, np.int16(audio * 32767))

def detectRange(path):

    img = cv.imread(path)
    h, _, _ = img.shape

    # faixa inferior da imagem, onde ficam os rótulos do eixo de tempo
    gray = cv.cvtColor(img[int(h * 0.9):, :, :], cv.COLOR_BGR2GRAY)

    # a imagem vem ampliada 3x com pixels "quadrados": desfaz a ampliação
    gray = cv.resize(gray, None, fx=1/3, fy=1/3, interpolation=cv.INTER_AREA)
    _, bin_img = cv.threshold(gray, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)

    # apaga as linhas verticais (borda do gráfico), mais altas que um dígito
    linhas = cv.morphologyEx(bin_img, cv.MORPH_OPEN, np.ones((9, 1), np.uint8))
    bin_img = cv.subtract(bin_img, linhas)
    gray[linhas > 0] = 255

    # recorta só a linha dos rótulos (último bloco de linhas com texto)
    tem_texto = (bin_img > 0).sum(axis=1) > 0
    fim = np.flatnonzero(tem_texto)[-1]
    ini = fim
    while ini > 0 and tem_texto[ini - 1]:
        ini -= 1
    faixa = gray[ini:fim + 1]

    # amplia para o OCR e acrescenta uma margem branca
    faixa = cv.resize(faixa, None, fx=4, fy=4, interpolation=cv.INTER_CUBIC)
    faixa = cv.copyMakeBorder(faixa, 20, 20, 20, 20, cv.BORDER_CONSTANT, value=255)

    cfg = "--psm 11 -c tessedit_char_whitelist=0123456789."
    data = pytesseract.image_to_data(faixa, config=cfg, output_type=pytesseract.Output.DICT)

    ticks = sorted(
        (data["left"][i], float(t))
        for i, t in enumerate(data["text"])
        if re.fullmatch(r"\d\.\d{3}", t.strip())
    )

    primeiro, ultimo = ticks[0][1], ticks[-1][1]
    return (primeiro, ultimo)
