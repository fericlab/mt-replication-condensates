import numpy as np
import matplotlib.pyplot as plt
import scipy.ndimage as ndi
from skimage.io import imread
import scipy.stats
from os.path import join
import pandas as pd
from scipy.ndimage import gaussian_filter
import skimage

filename = 'HSP-IMG2023.tif'    #enter file name
img = np.array(imread(filename))
STRED = img[0,:,:]
AF594 = img[1,:,:]

STRED_nor = np.zeros(STRED.shape, dtype = 'float64')
STRED_max = np.amax(STRED)
for i in range(STRED.shape[0]):
    for j in range(STRED.shape[1]):
        STRED_nor[i][j] = STRED[i][j]/STRED_max

AF594_nor = np.zeros(AF594.shape, dtype = 'float64')
AF594_max = np.amax(AF594)
for i in range(AF594.shape[0]):
    for j in range(AF594.shape[1]):
        AF594_nor[i][j] = AF594[i][j]/AF594_max    

imgav = (STRED_nor + AF594_nor)/2     #take average intensity of two channels
imgavg = gaussian_filter(imgav, 3)    #apply gaussian filter to the averaged image
binary_img = np.zeros((imgavg.shape[0],imgavg.shape[1]), dtype = 'float64')   #create binary image from the filtered grayscale image
thresh = 0.25    #set threshold of average intensity
for i in range(0,(imgavg.shape[0]-1)):
    for j in range(0,(imgavg.shape[1]-1)):
        if(imgavg[i, j] > thresh):
            binary_img[i, j] = 1
        else:
            binary_img[i, j] = 0

se = skimage.morphology.disk(1)   #create shape of a disk with diameter = 3
BW_2 = ndi.binary_dilation(binary_img,structure = se).astype(binary_img.dtype)    #dilate the binary image using the disk created, BW_2 dtype = 'float64'
BW_3 = ndi.binary_fill_holes(BW_2).astype(binary_img.dtype)    #fill in holes of the dilated image, BW_3 dtype = 'float64'
BW_4 = skimage.morphology.label(BW_3,connectivity=2).astype(binary_img.dtype)    #label individual droplets with different number, BW_5 dtype = 'int64'

num_2 = np.amax(BW_4)   #number of individual droplets in the image
num_2 = num_2.astype(int)

pixelcount_2 = np.zeros(num_2).astype(int)    #create an array for number of pixels in each droplet
for a in range(1,num_2+1):
    x = 0   #count number of pixels in each droplets
    for i in range(BW_4.shape[0]):
        for j in range(BW_4.shape[1]):
            if BW_4[i][j] == a:
                x = x+1
                pixelcount_2[a-1] = x
                
pixel = 0
for a in range(1,num_2+1):
    TFAM_2 = np.zeros((1,pixelcount_2[a-1]),dtype = 'float64')
    DNA_2 = np.zeros((1,pixelcount_2[a-1]),dtype = 'float64')

    y = 0
    for i in range(BW_4.shape[0]):
        for j in range(BW_4.shape[1]):
            if BW_4[i][j] == a:
                TFAM_2[0][y] = STRED[i][j]
                DNA_2[0][y] = AF594[i][j]
                y = y+1

    TFAMnor_2 = np.zeros((1,pixelcount_2[a-1]),dtype = 'float64')
    DNAnor_2 = np.zeros((1,pixelcount_2[a-1]),dtype = 'float64')

    for i in range(pixelcount_2[a-1]):
        TFAMnor_2[0][i] = (TFAM_2[0][i])/float((2**16))
        DNAnor_2[0][i] = (DNA_2[0][i]/float(2**16))

    if len(TFAMnor_2[0]) > pixel:
        r = round((scipy.stats.pearsonr(TFAMnor_2[0], DNAnor_2[0]).statistic),2)
        pvalue = scipy.stats.pearsonr(TFAMnor_2[0], DNAnor_2[0]).pvalue
        pixel = len(TFAMnor_2[0])

print("r=", r)