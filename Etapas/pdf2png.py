import pymupdf

artigo = pymupdf.open('PDFs/content_2011_2_30_60024.pdf')
artigo[1].get_pixmap(dpi=600).save('pagina2.png')