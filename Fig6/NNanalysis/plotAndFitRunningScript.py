import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import matplotlib

matplotlib.rc('xtick', labelsize=13) 
matplotlib.rc('ytick', labelsize=13) 

df = pd.read_csv(r'4ChannelImages-cell04-8x-threshold1500.csv')
distDict = df.to_dict()

for key in distDict.keys():
    index = (np.isnan([distDict[key][dist] for dist in distDict[key].keys()]) == False)
    distDict[key] = list(np.array([distDict[key][dist] for dist in distDict[key].keys()])[index])

"""
dictDist = df.to_dict()
distDict = {}
for key in dictDist.keys():
    list_ = []
    for key2 in dictDist[key].keys():
        if np.isnan(dictDist[key][key2]) == False:
            list_.append(dictDist[key][key2])
    distDict[key] = list_
"""

def plot_loghist(x, bins, plot):
  hist, bins = np.histogram(x, bins=bins, range=(0.001, 10))
  logbins = np.logspace(np.log10(bins[0]),np.log10(bins[-1]),len(bins))
  n, hist2, bins2 = plot.hist(x, bins=logbins, alpha = 0.5) # Density = true
  plot.set_xscale('log')
  return n, logbins

def loghist(x, binarray, plot):
    logbins = np.logspace(np.log10(binarray[0]),np.log10(binarray[-1]), len(binarray))
    n, hist2, bins2 = plot.hist(x, bins=logbins, alpha = 0.5, range = (0.01, 10)) # Density = true
    plot.set_xscale('log')
    return  n, hist2, bins2, logbins

def gauss(x, mu, sigma, A):
    return (A**2)*np.exp(-(x-mu)**2/(2*sigma**2))

def logbimodal(x, mu1, s1, A1, mu2, s2, A2):
    return gauss(x, mu1, s1, A1) + gauss(x, mu2, s2, A2)

def get_corrs(distDict):
    tempDict = {}
    for key in distDict.keys():
        if key[0] in tempDict.keys():
            tempDict[key[0]].append(distDict[key])
        else:
            tempDict[key[0]] = []
            tempDict[key[0]].append(distDict[key])

    corr_dict = {}
    for key in tempDict.keys():
        corr_dict[key] = [np.corrcoef(tempDict[key][0], tempDict[key][1])[0, 1], len(tempDict[key][0])]
        
    return corr_dict

def corr_CI(corrs, ns):
    upper = []
    lower = []
    for i in range(len(corrs)):
        zr = 0.5*np.log((1+corrs[i])/(1-corrs[i]))
        ur = zr + 1.96*np.sqrt(1/(ns[i] - 3))
        lr = zr - 1.96*np.sqrt(1/(ns[i] - 3))
        upper.append(np.tanh(ur) - corrs[i])
        lower.append(corrs[i] - np.tanh(lr))           
        
    return [upper, lower]
    
np.log(np.exp(1))
#______________________________________________________________________________
# Plotting distributions in counts

#fig, ax = plt.subplots(1, len(distDict.keys()), figsize = (len(distDict.keys())*4+2, 4))
fig, ax = plt.subplots(2, len(distDict.keys())//2, figsize = (len(distDict.keys())*2+3, 8))
fig.suptitle('Distributions of Distance Between Channels')
c1 = 0
c2 = 0
for key in distDict.keys():
    p0_ = []
    if key == '3 vs 1':
        key2 = 'EdU vs DNA'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    elif key == '3 vs 4':
        key2 = 'EdU vs mtSSB'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    elif key == '1 vs 3':
        key2 = 'DNA vs EdU'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    elif key == '1 vs 4':
        key2 = 'DNA vs mtSSB'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    elif key == '4 vs 3':
        key2 = 'mtSSB vs EdU'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    elif key == '4 vs 1':
        key2 = 'mtSSB vs DNA'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    elif key == '2 vs 1':
        key2 = 'TFAM vs DNA'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    elif key == '1 vs 2':
        key2 = 'DNA vs TFAM'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    elif key == '3 vs 2':
        key2 = 'EdU vs TFAM'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    elif key == '4 vs 2':
        key2 = 'mtSSB vs TFAM'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    elif key == '2 vs 3':
        key2 = 'TFAM vs EdU'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    elif key == '2 vs 4':
        key2 = 'TFAM vs mtSSB'
        p0_ = [1,0.1, 20, 1, 0.1, 20]
    else: 
        key2 = key
        p0_ = [1,0.1, 20, 1, 0.1, 20]
        
    hist, bins = plot_loghist(distDict[key], 35, ax[c1][c2])
    b1 = bins[1:]
    b2 = bins[:-1]
    x_pmf = (b1 + b2)/2
    ax[c1][c2].set_xscale('log')
    ax[c1][c2].set_xlabel('Distance (log microns)')
    ax[c1][c2].set_ylabel('Count', labelpad = -5)
    ax[c1][c2].set_ylim((0,100))
    ax[c1][c2].set_xlim((0.005,16))
    ax[c1][c2].set_box_aspect(4/5)
    ax[c1][c2].title.set_text(key2)
    #param, cov = curve_fit(logbimodal, np.log(x_pmf), hist, maxfev = 10000, p0 = p0_)
    param, cov = curve_fit(logbimodal, np.log(x_pmf), hist, maxfev = 100000, p0 = [-0.9, 0.2, 5,-0.1, 0.2, 5])
    x_ = np.linspace(-7, 10, 1000)
    ax[c1][c2].plot(np.exp(x_), logbimodal(x_, *param))
    ax[c1][c2].plot(np.exp(x_), gauss(x_, *param[3:]), '--')
    ax[c1][c2].plot(np.exp(x_), gauss(x_, *param[:3]),'--')
    #ax[c].legend(['Combined', 'Lognormal 1', 'Lognormal 2'], prop={'size': 10})
    c2 += 1
    
    if c2 >= 6:
        c1 = 1
        c2 = 0
#plt.savefig('Nearest Neighbor counts cell04 20250507.svg')
plt.show()

#______________________________________________________________________________
# Plotting distributions in in probability density

l = len(distDict.keys()) + 1
fig1, ax1 = plt.subplots(int((l - l % 3)/3), 3, figsize = (16, (l - l % 3)/3 * 5))
fig1.suptitle('Probability Density of Distance between Channels')
c = 0
for key in distDict.keys():
    p0_ = []
    gauss1 = 0
    #gauss1 = 1
    if key == '3 vs 1':
        key2 = '$d_{EdU, mtDNA}$'
        #p0_ = [1, 1, 0.5, 1, 1, 0.5]
        gauss1 = 1
    elif key == '3 vs 4':
        key2 = '$d_{EdU, mtSSB}$'
        #p0_ = [1, 0.1, 0.5]
    elif key == '1 vs 3':
        key2 = '$d_{mtDNA, EdU}$'
        #p0_ = [1, 0.1, 0.5, 1, 0.1, 0.5]
        gauss1 = 1
        #ax1[int((c - c % 3)/3), c % 3].set_yticks([])
    elif key == '1 vs 4':
        key2 = '$d_{mtDNA, mtSSB}$'
        #p0_ = [1, 0.1, 0.5]
    elif key == '4 vs 3':
        key2 = '$d_{mtSSB, EdU}$'
        #p0_ = [1, 0.1, 0.5]
        #ax1[int((c - c % 3)/3), c % 3].set_yticks([])
    elif key == '4 vs 1':
        key2 = '$d_{mtSSB, mtRNA}$'
        #p0_ = [1, 0.1, 0.5]
    elif key == '4 vs 2':
        key2 = '$d_{mtSSB, TFAM}$'
        #p0_ = [1, 0.1, 0.5]
    elif key == '1 vs 2':
        key2 = '$d_{mtDNA, TFAM}$'
        #p0_ = [1, 0.1, 0.5]
    elif key == '3 vs 2':
        key2 = '$d_{EdU, TFAM}$'
        #p0_ = [1, 0.1, 0.5]
    elif key == '2 vs 1':
        key2 = '$d_{TFAM, DNA}$'
        #p0_ = [1, 0.1, 0.5]
    elif key == '2 vs 3':
        key2 = '$d_{TFAM, EdU}$'
        #p0_ = [1, 0.1, 0.5]
    elif key == '2 vs 4':
        key2 = '$d_{TFAM, mtSSB}$'
        #p0_ = [1, 0.1, 0.5]

    # ax1[int((c - c % 3)/3), c % 3].title.set_text(key2)
    ax1[int((c - c % 3)/3), c % 3].set_title(key2, fontsize = 20)
    hist, bins2, rects, logbins =loghist(distDict[key], bins, ax1[int((c - c % 3)/3), c % 3])
    
    for r in rects:
        r.set_height(r.get_height()/len(distDict[key]))
        
    b1 = logbins[1:]
    b2 = logbins[:-1]
    x_pmf = (b1 + b2)/2
    x_ = np.linspace(-7, 10, 1000)
    ax1[int((c - c % 3)/3), c % 3].set_xscale('log')
    ax1[int((c - c % 3)/3), c % 3].set_xlabel('Distance (log microns)', fontsize = 15)
    
    # if c == 0:
    #     ax1[int((c - c % 3)/3), c % 3].set_ylabel('Probability Density')
    ax1[int((c - c % 3)/3), c % 3].set_ylim((0,0.175))
    ax1[int((c - c % 3)/3), c % 3].set_xlim((0.00316,31.622))
    ax1[int((c - c % 3)/3), c % 3].set_box_aspect(4/5)
    
    param, cov = curve_fit(logbimodal, np.log(x_pmf), hist/len(distDict[key]), maxfev = 100000, p0= [-1, 0.2, 0.3, -0.1, 0.2, 0.4])
    ax1[int((c - c % 3)/3), c % 3].plot(np.exp(x_), logbimodal(x_, *param))
    ax1[int((c - c % 3)/3), c % 3].plot(np.exp(x_), gauss(x_, *param[3:]), '--')
    ax1[int((c - c % 3)/3), c % 3].plot(np.exp(x_), gauss(x_, *param[:3]),'--')
    
    every_nth = 2
    for n, label in enumerate(ax1[int((c - c % 3)/3), c % 3].yaxis.get_ticklabels()):
        if n % every_nth != 0:
            label.set_visible(False)
    
    #ax1[int((c - c % 3)/3), c % 3].legend(['Combined PDF', 'Lognormal 1', 'Lognormal 2'], prop={'size': 10})
    # try:
    #     if gauss1 == 1:    
    #         param, cov = curve_fit(logbimodal, np.log(x_pmf), hist/len(distDict[key]), maxfev = 100000, p0 = p0_)
    #         #param, cov = curve_fit(logbimodal, np.log(x_pmf), hist/len(distDict[key]), maxfev = 10000)
            
    #     else:
    #         param, cov = curve_fit(gauss, np.log(x_pmf), hist/len(distDict[key]), maxfev = 100000, p0 = p0_)
    #         #param, cov = curve_fit(gauss, np.log(x_pmf), hist/len(distDict[key]), maxfev = 10000)
    #     if gauss1 ==1 :    
    #         ax1[int((c - c % 3)/3), c % 3].plot(np.exp(x_), logbimodal(x_, *param))
    #         ax1[int((c - c % 3)/3), c % 3].plot(np.exp(x_), gauss(x_, *param[3:]), '--')
    #         ax1[int((c - c % 3)/3), c % 3].plot(np.exp(x_), gauss(x_, *param[:3]),'--')
    #         #ax1[int((c - c % 3)/3), c % 3].plot((x_), logbimodal(x_, *param))
    #         #ax1[int((c - c % 3)/3), c % 3].plot((x_), gauss(x_, *param[3:]), '--')
    #         #ax1[int((c - c % 3)/3), c % 3].plot((x_), gauss(x_, *param[:3]),'--')
    #         ax1[int((c - c % 3)/3), c % 3].legend(['Combined PDF', 'Lognormal 1', 'Lognormal 2'], prop={'size': 10})
    #     else:
    #         ax1[int((c - c % 3)/3), c % 3].plot(np.exp(x_), gauss(x_, *param))
    #         ax1[int((c - c % 3)/3), c % 3].legend(['Lognormal PDF'], prop={'size': 10})
    # except RuntimeError:
    #     pass
    c += 1

plt.savefig('Nearest Neighbor probability density combined 20250507-2.svg')
plt.show()

corr_dict = get_corrs(distDict)
corrs = []
ns = []
channels = []
for key in corr_dict.keys():
    corrs.append(corr_dict[key][0])
    ns.append(corr_dict[key][1])
    channels.append(key)
    
for i in range(len(channels)):
    if channels[i] == '1':
        channels[i] = 'mtRNA'
    elif channels[i] == '3':
        channels[i] = 'mtRNA Granule'
    elif channels[i] == '4':
        channels[i] = 'mtDNA'

CIs = corr_CI(corrs, ns)

ax1[int((c - c % 3)/3), c % 3].bar(channels, corrs, yerr = CIs, alpha = 0.5, capsize = 10, zorder = 1)
ax1[int((c - c % 3)/3), c % 3].set_box_aspect(5/4.5)
ax1[int((c - c % 3)/3), c % 3].set_ylabel('Nearest Neighbor Covariances')
ax1[int((c - c % 3)/3), c % 3].set_ylim((0, 1))
plt.show()

plt.show()
#fig1.savefig('fig1.eps')











