

import numpy as np
import matplotlib.pyplot as plt
import scipy.ndimage as ndi
from skimage.io import imread
import scipy.stats
from os.path import join
import pandas as pd

summary_file = pd.read_csv(r'4ChannelImages-cell03-6x-threshold1500.csv')
d_2to1 = summary_file['2 vs 1'].to_numpy()
d_2to1 = d_2to1[~np.isnan(d_2to1)]
d_2to1 = d_2to1[(d_2to1 >= 0) & (d_2to1 <= 100)]

d_3to1 = summary_file['3 vs 1'].to_numpy()
d_3to1 = d_3to1[~np.isnan(d_3to1)]
d_3to1 = d_3to1[(d_3to1 >= 0) & (d_3to1 <= 100)]

d_4to1 = summary_file['4 vs 1'].to_numpy()
d_4to1 = d_4to1[~np.isnan(d_4to1)]
d_4to1 = d_4to1[(d_4to1 >= 0) & (d_4to1 <= 100)]

d_1to2 = summary_file['1 vs 2'].to_numpy()
d_1to2 = d_1to2[~np.isnan(d_1to2)]
d_1to2 = d_1to2[(d_1to2 >= 0) & (d_1to2 <= 100)]

d_3to2 = summary_file['3 vs 2'].to_numpy()
d_3to2 = d_3to2[~np.isnan(d_3to2)]
d_3to2 = d_3to2[(d_3to2 >= 0) & (d_3to2 <= 100)]

d_4to2 = summary_file['4 vs 1'].to_numpy()
d_4to2 = d_4to2[~np.isnan(d_4to2)]
d_4to2 = d_4to2[(d_4to2 >= 0) & (d_4to2 <= 100)]

d_1to3 = summary_file['1 vs 3'].to_numpy()
d_1to3 = d_1to3[~np.isnan(d_1to3)]
d_1to3 = d_1to3[(d_1to3 >= 0) & (d_1to3 <= 100)]

d_2to3 = summary_file['2 vs 3'].to_numpy()
d_2to3 = d_2to3[~np.isnan(d_2to3)]
d_2to3 = d_2to3[(d_2to3 >= 0) & (d_2to3 <= 100)]

d_4to3 = summary_file['4 vs 3'].to_numpy()
d_4to3 = d_4to3[~np.isnan(d_4to3)]
d_4to3 = d_4to3[(d_4to3 >= 0) & (d_4to3 <= 100)]

d_1to4 = summary_file['1 vs 4'].to_numpy()
d_1to4 = d_1to4[~np.isnan(d_1to4)]
d_1to4 = d_1to4[(d_1to4 >= 0) & (d_1to4 <= 100)]

d_2to4 = summary_file['2 vs 4'].to_numpy()
d_2to4 = d_2to4[~np.isnan(d_2to4)]
d_2to4 = d_2to4[(d_2to4 >= 0) & (d_2to4 <= 100)]

d_3to4 = summary_file['3 vs 4'].to_numpy()
d_3to4 = d_3to4[~np.isnan(d_3to4)]
d_3to4 = d_3to4[(d_3to4 >= 0) & (d_3to4 <= 100)]

def plot_loghist(x, bins):
  hist, bins = np.histogram(x, bins=bins)
  logbins = np.logspace(np.log10(bins[0]),np.log10(bins[-1]),len(bins))
  plt.hist(x, bins=logbins)
  plt.xscale('log')
  plt.xlim(0.01, 10)

list = [
    d_2to1, d_3to1, d_4to1,
    d_1to2, d_3to2, d_4to2,
    d_1to3, d_2to3, d_4to3,
    d_1to4, d_2to4, d_3to4
]

namelist = [
    'd_2to1', 'd_3to1', 'd_4to1',
    'd_1to2', 'd_3to2', 'd_4to2',
    'd_1to3', 'd_2to3', 'd_4to3',
    'd_1to4', 'd_2to4', 'd_3to4'
]

f, axs = plt.subplots(4,3, figsize = (18,25))
for i in range(1,13):
    plt.subplot(4,3,i)
    plot_loghist(list[i-1], 35)
    plt.title(namelist[i-1])
    plt.xlabel('distance (micron)')

plt.show()