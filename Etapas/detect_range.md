# Detecção dos ranges de áudio com OCR

O pipeline para extração do range de segundos do áudio ocorre em algumas etapas de
pré-processamento com OpenCV e extração de dados da imagem utilizando a biblioteca
de OCR pytesseract. O algoritmo realiza uma série de operações sobre as imagens a
fim de garantir a extração correta dos dígitos numéricos do gráfico. A função `detectRange` está implementada em Etapas/functions.py

## Pipeline

1. Corte, redução e binarização
    Primeiramente o algoritmo realiza um corte na imagem para
    extração da linha com os rótulos numéricos do eixo x, convertendo-a para
    grayscale. Após isso, realiza uma redução da imagem em escala 1/3.

2. Linhas verticais
    Em seguida, apagam-se as linhas verticais do gráfico. Para isso,
    utilizamos `cv.morphologyEx` sobre a imagem binarizada,
    depois aplicamos uma subtração para remover essas
    linhas e usamos as linhas como máscara na imagem em gray. Isso é
    feito para que o OCR não confunda linhas com texto.

3. Recorte de rótulos
    O algoritmo conta, para cada linha da imagem, quantos pixels
    de texto ela possui. Partindo da última linha com texto, ele sobe
    enquanto a linha de cima também tiver texto e para no primeiro espaço
    vazio.

4. Ampliação e margem
    A imagem recortada é então ampliada 4x e recebe uma margem branca de 20 pixels,
    de forma que o OCR não perca dígitos de borda.

5. OCR e filtragem
    O pytesseract lê a faixa e apenas os textos no formato
    `d.ddd` são mantidos, utilizando regex, ordenados horizontalmente. O primeiro e o último valor
    são o intervalo de tempo que utilizamos para a construção do áudio.
