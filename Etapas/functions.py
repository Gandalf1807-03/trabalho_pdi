import numpy as np
import cv2 as cv

def correlation(h, coord: tuple[int, int], F_gray):
    hy, hx = h.shape
    Fy, Fx = F_gray.shape

    py, px = coord

    Ey = Fy + (hy - 1)
    Ex = Fx + (hx - 1)

    #construção da imagem extendida
    E = np.zeros((Ey, Ex), dtype=np.uint8)
    for i in range(0, Fy):
        for j in range(0, Fx):
            E[i + py][j + px] = F_gray[i][j]

    #produto interno
    G = np.zeros((Fy, Fx))
    for i in range(Fy):
        for j in range(Fx):
            G[i][j] = np.sum(h*E[i:i+hy,j:j+hx])

    G = np.clip(G, 0, 255).astype(np.uint8) #converte para uint8 para exibir

    return G

def correlationBGR(h_BGR, py, px, F):
    hy, hx, _ = h_BGR.shape
    Fy, Fx, channel = F.shape

    Ey = Fy + (hy - 1)
    Ex = Fx + (hx - 1)

    #construção da imagem extendida
    E = np.zeros((Ey, Ex, 3))
    for i in range(0, Fy):
        for j in range(0, Fx):
            E[i + py][j + px] = F[i][j]

    #produto interno
    G = np.zeros((Fy, Fx, 3))
    for i in range(Fy):
        for j in range(Fx):
                G[i][j] = np.sum(h_BGR*E[i:i+hy,j:j+hx], axis=(0,1))

    return G


def find_subarray(array, subarray):
    for i in range(len(array) - len(subarray) + 1):
        if np.array_equal(array[i:i+len(subarray)], subarray):
            return i

    return -1

def freqColumn(bin, intensity):
    ymax, xmax = bin.shape
    vfreq = np.zeros(xmax)
    for x in range(xmax):
        column = bin[0:ymax,x:x+1][0]
        count = 0
        for j in range(len(column)):
            if(column[j] == intensity):
                count += 1
        vfreq[x] = count

    return vfreq

def freqRow(img, intensity):
    ymax, xmax = img.shape
    vfreq = [0]*ymax
    for y in range(ymax):
        row = img[y:y+1,0:xmax][0]
        count = 0
        for i in range(len(row)):
            if(row[i] == intensity):
                count += 1
        vfreq[y] = count
    vfreq = np.array(vfreq)

    return vfreq


def isolateBlue(img, lower=(80,50,50), upper=(135,255,255)):
    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    mask = cv.inRange(hsv, lower, upper)
    img_blue = cv.bitwise_and(img, img, mask=mask)

    return img_blue

def gaussBlur(img, n, sig):
    k = cv.getGaussianKernel(n, sigma=sig)
    gauss = k @ k.T
    y, x = gauss.shape
    blurred = np.stack([
        correlation(gauss, (y//2,x//2), img[:,:,c]) for c in range(3)],
        axis=2)

    return blurred

def boardDetection(img):
    sobel_y = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=float)
    sobel_x = sobel_y.T

    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

    gy = correlation(sobel_y, (1,1), gray)
    gx = correlation(sobel_x, (1,1), gray)

    return np.hypot(gx,gy)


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
               if(entrou):
                    if(col[j] == 0):
                         b = j-1
                         break
          list.append(axis - (a + b)//2)
     return list

def findAxis(img):
     gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
     _,bin = cv.threshold(gray, 1, 255, cv.THRESH_BINARY)
     f = freqRow(bin, 255)

     pos = np.argmax(f)
     return pos