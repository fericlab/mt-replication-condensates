import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import scipy.ndimage as ndi
import pandas as pd
import xlrd
import skimage
import cv2
import imutils
from skimage.segmentation import clear_border
from skimage.io import imread
from scipy.ndimage import gaussian_filter
import openpyxl


#segmenting droplets from image
name = '9kb-5x-3-z15-x5'

disk = 1
thresh = 0.3

STRED_filepath = str('correlation coefficient 5x\\5x\\x5\\' + name + '-STRED.tif')
AF594_filepath = str('correlation coefficient 5x\\5x\\x5\\' + name + '-DAPI.tif')

STRED = imread(STRED_filepath)  #read STRED channel
AF594 = imread(AF594_filepath)  #read AF594 channel

STRED_nor = np.zeros(STRED.shape, dtype = 'float64')
STRED_max = np.amax(STRED)  #look for max intensity value
for i in range(STRED.shape[0]): #normalization by dividing with the max intensity
    for j in range(STRED.shape[1]):
        STRED_nor[i][j] = STRED[i][j]/STRED_max

AF594_nor = np.zeros(AF594.shape, dtype = 'float64')
AF594_max = np.amax(AF594)
for i in range(AF594.shape[0]):
    for j in range(AF594.shape[1]):
        AF594_nor[i][j] = AF594[i][j]/AF594_max

imgav = 0.5 * (STRED_nor + AF594_nor)     #take average intensity of normalized channels
imgavg = gaussian_filter(imgav, 3)    #apply gaussian filter to the averaged image

binary_img = np.zeros((imgavg.shape[0],imgavg.shape[1]), dtype = 'bool')   #create binary image from the filtered grayscale image according to the given threshold
for i in range(0,(imgavg.shape[0]-1)):
    for j in range(0,(imgavg.shape[1]-1)):
        if(imgavg[i, j] > thresh):
            binary_img[i, j] = True
        else:
            binary_img[i, j] = False

se = skimage.morphology.disk(disk)   #create shape of a disk with designated diameter
BW_2 = ndi.binary_dilation(binary_img,structure = se)    #dilate the binary image using the disk created, BW_2 dtype = 'float64'
BW_3 = ndi.binary_fill_holes(BW_2)   #fill in holes of the dilated image, BW_3 dtype = 'float64'
BW_4 = clear_border(BW_3, buffer_size = 3)
BW_5 = skimage.morphology.remove_small_objects(ar = BW_4, min_size = 50000)
BW_5 = np.rot90(BW_5, axes = (0,1))
BW_6 = skimage.morphology.label(BW_5,connectivity=2).astype('int')    #label individual droplets with different number, BW_5 dtype = 'int64'
plt.imshow(BW_6, cmap = 'gray')
plt.show()


num = np.amax(BW_6)   #look for number of individual droplets in the image (not including soluble phase)
num = num.astype(int)
pixelcount = np.zeros(num+1).astype(int)    #create an array for number of pixels in each droplet, where 0 refers to soluble phase
for a in range(num+1):
    x = 0   #count number of pixels in each droplets
    for i in range(BW_5.shape[0]):
        for j in range(BW_5.shape[1]):
            if BW_6[i][j] == a:
                x = x+1
                pixelcount[a] = x

print(num)
print(pixelcount)

#extract contour of droplets
workbook = openpyxl.Workbook()
ws = workbook.active
ws.title = 'Sheet1'
workbook.save(str('correlation coefficient 5x\\5x\\x5\\' + name + '-contour.xlsx'))

for a in range(1, num+1):
    BW_a = np.zeros(BW_6.shape, dtype = np.uint8)
    x_coordinate = np.zeros(pixelcount[a])
    y_coordinate = np.zeros(pixelcount[a])
    counter = 0
    for i in range(BW_a.shape[0]):
        for j in range(BW_a.shape[1]):
            if BW_6[i][j] == a:
                BW_a[i][j] = 1
                x_coordinate[counter] = i
                y_coordinate[counter] = j
                counter += 1
   
    sheetname = str('Sheet' + str(a))
    contours = cv2.findContours(BW_a, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    cnts = imutils.grab_contours(contours)
    cont = cnts[0]
    conts = []
    for j in range(len(cont)):
        conts.append(np.array(cont[j][0]))

    df = pd.DataFrame(conts)
    with pd.ExcelWriter(str('correlation coefficient 5x\\5x\\x5\\' + name + '-contour.xlsx'), engine = 'openpyxl', mode = 'a', if_sheet_exists = 'replace') as writer:
        df.to_excel(writer, sheet_name = sheetname, index = False, header = False)


#Calculate local curvature along extracted contour        
excel_5kb = pd.ExcelFile(str('correlation coefficient 5x\\5x\\x5\\') + name + '-contour.xlsx')
sheet_names = excel_5kb.sheet_names

curvature_stride10 = []

wb2 = openpyxl.Workbook()
ws = wb2.active
ws.title = 'Sheet1'
wb2.save(str('correlation coefficient 5x\\5x\\x5\\') + name + '-curvature-stride10.xlsx')

for i in range(len(sheet_names)):
    x_coordinate = excel_5kb.parse(sheet_names[i], usecols = 'A').to_numpy().flatten()
    y_coordinate = excel_5kb.parse(sheet_names[i], usecols = 'B').to_numpy().flatten()
    coor_data = np.vstack((x_coordinate, y_coordinate)).T
    
    new_x = []
    new_y = []
    for j in range(np.floor_divide(len(x_coordinate), 10)):
        new_x.append(x_coordinate[10*j])
        new_y.append(y_coordinate[10*j])
    
    f1x = np.gradient(np.array(new_x))
    f1y = np.gradient(np.array(new_y))
    f2x = np.gradient(f1x)
    f2y = np.gradient(f1y)
    curvature = (f2x*f1y - f1x*f2y)/(f1x*f1x + f1y*f1y)**1.5
        
    df2 = pd.DataFrame({'x value':new_x, 'y value':new_y, 'curv':curvature})
    with pd.ExcelWriter(str('correlation coefficient 5x\\5x\\x5\\') + name + '-curvature-stride10.xlsx', engine = 'openpyxl', mode = 'a', if_sheet_exists='replace') as writer:
        df2.to_excel(writer, sheet_name = sheet_names[i], index = False, header = False)


#calculate mean negative curvature for each droplet        
excel_2kb = pd.ExcelFile(str('correlation coefficient 5x\\5x\\x5\\') + name + '-curvature-stride10.xlsx')
sheet_names = excel_5kb.sheet_names

MNG = []

for i in range(len(sheet_names)):
    curv = excel_2kb.parse(sheet_names[i], usecols = 'C').to_numpy().flatten().tolist()
    neg_curv = [j for j in curv if j <= 0]
    MNG.append(np.mean(neg_curv))

df = pd.DataFrame({name: MNG})
with pd.ExcelWriter('correlation coefficient 5x\\5x\\x5\\MNC.xlsx', engine = 'openpyxl', mode = 'a', if_sheet_exists='overlay') as writer:
    df.to_excel(writer, sheet_name = 'Sheet1', startcol = 26, header = True, index = False)