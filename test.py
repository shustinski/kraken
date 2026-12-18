from PIL import Image
import numpy as np


def main():
    p = "Z:\\R\\STM32L151_PoliWM4_BS_0563.jpg"
    im = np.array(Image.open(p))
    #print(im)
    n_min = 50
    n_max = 220
    scale = 256 / (n_max - n_min)
    nim = (np.clip(im, n_min, n_max) - n_min) * scale
    # _im = Image.fromarray(nim)
    _im = Image.fromarray(nim.astype('uint8'), mode='L')
    _im.save(p[:-4] + "_edit_50.bmp")



if __name__ == '__main__':
    main()