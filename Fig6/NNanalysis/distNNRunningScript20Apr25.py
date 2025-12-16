import os
import numpy as np
import matplotlib.pyplot as plt
import droplet20Apr25  as drop
import zcentroidFinder20April25 as zc
import distNN20Apr25 as dNN
from scipy.optimize import curve_fit
import pandas as pd
import sys

directory = r"test"

files = os.listdir(directory)

# z height
zHeight = 0.130

output = drop.condensate(directory, 
                         0.035,  
                         intensities = [1000, 500, 5000, 2000],
                         timesteps = [1] ,
                         zstacks = [4,16],
                         channels = [1,2,3,4],
                         windowsizes = [5],
                         masksizes = [4],
                         # backints = 'Calculated',
                         #plot = 'Suppress',
                         #clahe = True
                         )

_, _, distance_dict_list, _, _ = dNN.distanceNN(output, zHeight, False, False)
self_distance_list, _, objs = dNN.self_distNN(output, zHeight, False, False)

distance_dict = {}
for i in distance_dict_list:
    for key in i.keys():
        if key in distance_dict:
           distance_dict[key] += [obj[0] for obj in i[key]]
        else:
            distance_dict[key] = [obj[0] for obj in i[key]]
            
self_distance_dict = {}
for i in self_distance_list:
    for key in i.keys():
        if key in self_distance_dict:
            self_distance_dict[key] += i[key]
        else:
            self_distance_dict[key] = i[key]
            

temp = []
for key in distance_dict.keys():
    temp.append(len(distance_dict[key]))
max_ = max(temp)
for key in distance_dict.keys():
    distance_dict[key] = list(distance_dict[key]) + [None] * (max_ - len(distance_dict[key]))


df = pd.DataFrame(distance_dict)
#df.to_csv('4ChannelImages-cell03-6x-[1000-1000-6000-1500].csv', index=False)

def plot_loghist(x, bins, plot):
  hist, bins = np.histogram(x, bins=bins, range=(0.001, 10))
  logbins = np.logspace(np.log10(bins[0]),np.log10(bins[-1]),len(bins))
  n, hist2, bins2 = plot.hist(x, bins=logbins, alpha = 0.5) # Density = true
  plot.set_xscale('log')
  return n, logbins

for i in self_distance_dict.keys():
    fig, ax = plt.subplots()
    
    if i == 1:
        fig.suptitle('Distances to Nearest Puncta within 1st Channel')
    if i == 2:
        fig.suptitle('Distances to Nearest Puncta within 2nd Channel')
    if i == 3:
        fig.suptitle('Distances to Nearest Puncta within 3rd Channel')
    if i == 4:
        fig.suptitle('Distances to Nearest Puncta within 4th Channel')
    
    plot_loghist(self_distance_dict[i], 35, ax)
    ax.set_xlabel('Distance Log Microns')
    ax.set_ylabel('count')
    ax.set_ylim((0,200))
    plt.show()
    
final_destination = []
for i in objs:
    final_destination += i

channel = []
for i in [1, 2, 3, 4]:
    channel.append([obj for obj in final_destination if obj.channel == i])
    
for c in channel:
    plt.title('Size v. Intensity at channel ' + str(c[0].channel))
    plt.scatter([obj.punctumIntensity for obj in c], [obj.majorSize for obj in c])
    plt.ylabel('Major Axis Size, microns')
    plt.xlabel('Grayscale intensity')
    plt.ylim((0,1.2))
    plt.show()

l = []
for i in objs:
    l += i 
    
l1 = [obj for obj in l if obj.channel == 1]
l2 = [obj for obj in l if obj.channel == 2]
l3 = [obj for obj in l if obj.channel == 3]
l4 = [obj for obj in l if obj.channel == 4]

sub1 = [obj for obj in l1 if obj.majorSize < 0.4 and obj.punctumIntensity < 5000]
sub2 = [obj for obj in l2 if obj.majorSize < 0.4 and obj.punctumIntensity < 5000]
sub3 = [obj for obj in l3 if obj.majorSize < 0.4 and obj.punctumIntensity < 5000]
sub4 = [obj for obj in l4 if obj.majorSize < 0.4 and obj.punctumIntensity < 5000]

sub = sub1+sub2+sub3+sub4

sub_dict = {}

for i in sub1:
    for key in i.characteristics['dist'].keys():
        if key == 1:
            continue
        if '1 vs '+ str(key) in sub_dict:
            sub_dict['1 vs '+ str(key)].append(i.characteristics['dist'][key][0])
        else:
            sub_dict['1 vs '+ str(key)] = [i.characteristics['dist'][key][0]]
            
for i in sub2:
    for key in i.characteristics['dist'].keys():
        if key == 2:
            continue
        if '2 vs '+ str(key) in sub_dict:
            sub_dict['2 vs '+ str(key)].append(i.characteristics['dist'][key][0])
        else:
            sub_dict['2 vs '+ str(key)] = [i.characteristics['dist'][key][0]]
            
for i in sub3:
    for key in i.characteristics['dist'].keys():
        if key == 3:
            continue
        if '3 vs '+ str(key) in sub_dict:
            sub_dict['3 vs '+ str(key)].append(i.characteristics['dist'][key][0])
        else:
            sub_dict['3 vs '+ str(key)] = [i.characteristics['dist'][key][0]]
            
for i in sub4:
    for key in i.characteristics['dist'].keys():
        if key == 4:
            continue
        if '4 vs '+ str(key) in sub_dict:
            sub_dict['4 vs '+ str(key)].append(i.characteristics['dist'][key][0])
        else:
            sub_dict['4 vs '+ str(key)] = [i.characteristics['dist'][key][0]]
            
temp = []
for key in sub_dict.keys():
    temp.append(len(sub_dict[key]))
max_ = max(temp)
for key in sub_dict.keys():
    sub_dict[key] = list(sub_dict[key]) + [None] * (max_ - len(sub_dict[key]))


df = pd.DataFrame(sub_dict)
#df.to_csv('4ChannelSubset-cell04-8x.csv', index=False)

def plot_loghist2(x, bins, plot, c):
  hist, bins = np.histogram(x, bins=bins, range=(0.001, 10))
  logbins = np.logspace(np.log10(bins[0]),np.log10(bins[-1]),len(bins))
  n, hist2, bins2 = plot.hist(x, bins=logbins, alpha = 0.5, color = c) # Density = true
  plot.set_xscale('log')
  return n, logbins


a = [obj.characteristics['dist'][3][0] for obj in channel[1] if obj.characteristics['dist'][4][0] < 0.5]
b = [obj.characteristics['dist'][3][0] for obj in channel[1]]

fig, ax = plt.subplots()
plot_loghist2(a, 35, ax, 'r')
plot_loghist2(b, 35, ax, 'b')
plt.show()
    

