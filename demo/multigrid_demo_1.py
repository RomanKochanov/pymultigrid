import json

import numpy as np

import matplotlib as mpl
import pylab as pl
import matplotlib.pyplot as plt

from matplotlib.gridspec import GridSpec

from multigrid import *

##############
## PLOTTING ##
##############
def plot_line_profile_with_ranges(profile_center,nu_start,nu_steps,grids,radia,cutoff,figsize=None,logscale=True,xlim=None,ylim=None,outfile=None):
    """
    Plot all grids on a single axis to show the ranges with a color scheme.

    Inputs:
       profile_center - center of the line profile in cm-1
       nu_start - start wavenumber of all grids
       nu_steps - steps of grids (from finest to coarsest)
       grids - list of grids
       grid - array of grid values, can be non-zero       
       radia - radia (outer bounds) of grids, relative to the profile center
       cutoff - cutoff for the line wing that exceeds the main line interval [profile_center-D,profile_center+D]

       figsize - figure size (optional)

    ATTENTION!!! All grids must be equal, i.e. have the same bounds and step. 
    This is needed to be able to plot them on one single axis.
    """
    # check if all grids are equal
    from functools import reduce
    assert reduce(lambda a,b: a and b,[len(grids[i])==len(grids[i+1]) for i in range(len(grids)-1)]), 'grids are different'

    # set the zero values to NaN: useful when plotting grids
    grids = nanify_grids(grids)
    
    Nu = profile_center

    # set figure size
    if figsize: plt.rcParams['figure.figsize'] = figsize
    
    # set color scheme or grids
    COLORS = ['black','green','blue','red','magenta','purple','cyan','yellow']
    
    # draw the calculated grids using coloring scheme
    for i in range(ngrids):
        nu_step = nu_steps[i]
        color = COLORS[i]
        valgrid = grids[i]
        tval = radia[i]
        nu_end = nu_start + nu_step*(len(valgrid)-1)
        #wngrid = np.arange(nu_start,nu_end,nu_step)    
        wngrid = np.linspace(nu_start,nu_end,len(valgrid))
        pl.plot(wngrid,valgrid,color=color,marker='.',linestyle='') # plot line profile on current range
        pl.vlines([Nu-tval,Nu+tval],ymin=0,ymax=1,color=color)
        pl.text(Nu+tval+2*nu_step,0.7,'$2^{%d}T$'%i,color=color,fontsize=15)
        tval0 = tval
    
    pl.vlines(Nu,ymin=0,ymax=1,color=COLORS[0],linestyle='--')
    
    if xlim: pl.xlim(xlim)
    if ylim: pl.ylim(ylim)

    if True: pl.xlabel('Wavenumber / $cm^{-1}$')
    if True: pl.ylabel('Absorption / $cm^2/molec$')
    
    pl.grid(True)
    
    if logscale: pl.yscale('log')

    if outfile: pl.savefig(outfile)
    
    pl.show()

def plot_grids_sum(nu_start,nu_steps,grids,radia,cutoff,figsize=None,logscale=True,xlim=None,ylim=None,marker='.',linestyle='',color='black',outfile =None):
    """
    Plot sum of all grids on one axis.

    Inputs:
       nu_start - start wavenumber of all grids
       nu_steps - steps of grids (from finest to coarsest)
       grids - list of grids
       grid - array of grid values, can be non-zero       
       radia - radia (outer bounds) of grids, relative to the profile center
       cutoff - cutoff for the line wing that exceeds the main line interval [profile_center-D,profile_center+D]

       figsize - figure size (optional)

    ATTENTION!!! All grids must be equal, i.e. have the same bounds and step. 
    This is needed to be able to plot them on one single axis.
    """
    # check if all grids are equal
    from functools import reduce
    assert reduce(lambda a,b: a and b,[len(grids[i])==len(grids[i+1]) for i in range(len(grids)-1)]), 'grids are different'

    # set the zero values to NaN: useful when plotting grids
    #grids = nanify_grids(grids)
    
    # set figure size
    if figsize: plt.rcParams['figure.figsize'] = figsize

    # get nu_step
    nu_step = nu_steps[0]

    # sum up grids to a single grid and plot
    valgrid = sum(grids)
    nu_end = nu_start + nu_step*(len(valgrid)-1)
    #wngrid = np.arange(nu_start,nu_end,nu_step)
    wngrid = np.linspace(nu_start,nu_end,len(valgrid))
    pl.plot(wngrid,valgrid,color=color,marker=marker,linestyle=linestyle)
    if xlim: pl.xlim(xlim)
    if ylim: pl.ylim(ylim)    
    pl.xlabel('Wavenumber / $cm^{-1}$')
    pl.ylabel('Absorption / $cm^2/molec$')
    pl.grid(True)    
    if logscale: pl.yscale('log')
    if outfile: pl.savefig(outfile)
    pl.show()
    
def plot_grids(nu_start,nu_steps,grids,radia,cutoff,figsize=None,logscale=True,xlim=None,ylim=None,marker='.',
               linestyle='',grid_corrs=None,DEBUG=True,show_radia=False,show_corrs=False,show_corr_vlines=True,
               radia_center=None,separate_axes=True,outfile=None):
    """
    Plot all grids with a given color scheme.

    Inputs:
       nu_start - start wavenumber of all grids
       nu_steps - steps of grids (from finest to coarsest)
       grids - list of grids
       grid - array of grid values, can be non-zero       
       radia - radia (outer bounds) of grids, relative to the profile center
       cutoff - cutoff for the line wing that exceeds the main line interval [profile_center-D,profile_center+D]

       figsize - figure size (optional)

       separate_axes - use separate axes for each grid; if false, all grids will be plotted on a single axis
    """
    # set the zero values to NaN: useful when plotting grids
    grids = nanify_grids(grids)
    
    # set figure size
    if figsize: plt.rcParams['figure.figsize'] = figsize
    
    # set color scheme or grids
    COLORS = ['black','green','blue','red','magenta','purple','cyan','yellow']

    # draw the calculated grids using coloring scheme
    for i in range(ngrids):
        
        if separate_axes: pl.subplot(ngrids,1,i+1)
        
        nu_step = nu_steps[i]
        color = COLORS[i]
        valgrid = grids[i]
        nu_end = nu_start + nu_step*(len(valgrid)-1)
        #wngrid = np.arange(nu_start,nu_end,nu_step)    
        wngrid = np.linspace(nu_start,nu_end,len(valgrid))
        
        if DEBUG: print('DEBUG: plot_grids: len(wngrid) %d, nu_step %f, nu_start %f, nu_end %f'%(len(wngrid),nu_step,nu_start,nu_end))
        if DEBUG: print('DEBUG: plot_grids: wngrid[:10]:',wngrid[:10])    

        # plot line profile on current range
        pl.plot(wngrid,valgrid,color=color,marker=marker,linestyle=linestyle)

        # plot radia for one chosen line centered in radia_center
        if show_radia: 
            plot_radia(radia,radia_center,colors=COLORS)

        # plot corrections
        if i>0 and show_corrs:
            grid_corr = grid_corrs[i-1]
            corrs_x = []; corrs_y = []
            # start with the offset equal to the step of the previous grid
            nu = nu_start + nu_steps[i-1] 
            for j in range(len(grid_corr)):
                if grid_corr[j]>=0:
                    if show_corr_vlines: 
                     #print(i,j,nu)
                        plt.axvline(nu,color=color,alpha=0.5,linestyle='--')
                    if grid_corr[j]>0:
                        corrs_x.append(nu)
                        corrs_y.append(grid_corr[j])
                nu += nu_step
            #pl.plot(corrs_x,corrs_y,marker='s',linestyle='',color=color)
            pl.plot(corrs_x,corrs_y,marker='s',linestyle='',color='black')

        # create axes
        if separate_axes or i==ngrids-1: 
            pl.grid(True)    
            if xlim: pl.xlim(xlim)
            if ylim: pl.ylim(ylim)                
            if logscale: pl.yscale('log')

    pl.xlabel('Wavenumber / $cm^{-1}$')
    
    if outfile: pl.savefig(outfile)
    
    pl.show()

def plot_radia(radia,radia_center,colors=None):
    """ plot radia around some center """
    
    assert radia is not None
    assert radia_center is not None
    
    if colors is None: colors = ['black','green','blue','red','magenta','purple','cyan','yellow']

    # plot center
    #pl.vlines([radia_center],color='black',linestyle='--')
    plt.axvline(radia_center,color='black',linestyle='--')

    # plot radia
    for rad,color in zip(radia,colors):
        #pl.vlines([radia_center-rad,radia_center+rad],color=color)
        plt.axvline(radia_center-rad,color=color)
        plt.axvline(radia_center+rad,color=color)

#########################
# MULTIGRID LIBRARY END #
#########################
        
        
##########################################################
# SAMPLE MULTIGRID CALCULATION FOR A SINGLE LINE PROFILE #
##########################################################
# Calculate a single line profile on a test set of grids with same step.

# set the range and step 
nu_start = 1900
nu_end = 2200
#nu_step = 0.01
nu_step = 0.05

# get the number of points in grids
npnts = int((nu_end-nu_start)/nu_step)

# set the number of test grids (can be tweaked)
ngrids = 4

# create empty grids
GRIDS = [np.zeros(npnts) for i in range(ngrids)]

# create step list for grids
NU_STEPS = [nu_step for i in range(ngrids)]

# create arbitrary radia that define the grid ranges (in cm-1)
#RADIA = []; rad0 = 10
#for i in range(ngrids):
#    RADIA.append(rad0)
#    rad0 += 10
RADIA = []; rad0 = 2
for i in range(ngrids):
    RADIA.append(rad0)
    rad0 += rad0    

# set the line cutoff (in cm-1)
cutoff = 15

###############
# TEST LINE 1 #
###############
#Nu = 2050 # line center, cm-1
#Sw = 1.0 # dummy line intensity
#GammaD = 0.01 # Doppler broadening halfwidth, cm-1
#Gamma0 = 0.5 # Lorentz broadening halfwidth, cm-1
#Delta0 = 0.0 # pressure-induced line shift, cm-1

###############
# TEST LINE 2 #
###############
Nu = 2050 # line center, cm-1
Sw = 1.0 # dummy line intensity
GammaD = 0.01 # Doppler broadening halfwidth, cm-1
Gamma0 = 0.5 # Lorentz broadening halfwidth, cm-1
Delta0 = 0.0 # pressure-induced line shift, cm-1

# calculate profile on the test set of grids
count = calc_profile_multigrid(
    profile_func = profile_voigt,
    profile_center = Nu,
    profile_intensity = Sw,
    profile_params = [GammaD,Gamma0,Delta0],
    nu_start = nu_start,
    nu_steps = NU_STEPS,
    grids = GRIDS,
    radia = RADIA,
    cutoff = cutoff,
    DEBUG=False
)

print('nu_start:',nu_start)
print('nu_end:',nu_end)
print('Largest radius D:',RADIA[-1])
print('D+cutoff:',RADIA[-1]+cutoff)
print('Number of calls to line profile:',count)

# PLOT THIS LINE ON A SINGLE GRID

plot_line_profile_with_ranges(
    profile_center = Nu,
    nu_start = nu_start,
    nu_steps = NU_STEPS,
    grids = GRIDS,
    radia = RADIA,
    cutoff = cutoff,
    figsize = (17,10),
    logscale = True,
    #xlim = (nu_start,nu_end),
    #xlim = (2000,2100),
    xlim = (2020,2080),
    #xlim = (1975,2125),
    ylim = None,
    outfile = 'single_line_ranges.png'
)

# PLOT THE SAME LINE ON MULTIPLE GRIDS

plot_grids(
    nu_start = nu_start,
    nu_steps = NU_STEPS,
    grids = GRIDS,
    radia = RADIA,
    cutoff = cutoff,
    figsize=(17,10),
    logscale=True,
    #xlim=(nu_start,nu_end),
    #xlim=(1975,2125),
    xlim = (2020,2080),
    ylim=(5.0E-6,1),
    DEBUG=False,
    outfile = 'single_line_ranges_separate.png',
)


#####################
# GENERATE TEST SET #
#####################

TEST_SET = 4

if TEST_SET == 1:
    
    # GENERATE RANDOM TEST LINE SET

    nlines = 50

    Nu_vals = np.random.uniform(nu_start,nu_end,nlines) # random line centers, cm-1
    Sw_vals = np.random.uniform(0,1,nlines) # random line intensities
    GammaD_vals = np.random.uniform(0.001,0.01,nlines) # random Doppler broadening halfwidths, cm-1
    Gamma0_vals = np.random.uniform(0.05,0.5,nlines) # random Lorentz broadening halfwidths, cm-1
    Delta0_vals = np.random.uniform(0.01,0.1,nlines) # random pressure-induced line shifts, cm-1

    radia_center = Nu_vals[0]

elif TEST_SET == 2:

    # GENERATE DETERMINISTIC TEST LINE SET

    nlines = 5

    Nu_vals = [2187.788053772254,1992.9128144896529,2010.5460011333078,2156.310929146653,2158.495597749058,]
    Sw_vals = [0.08598350816066935,0.0926763003527179,0.7485047977900731,0.0007477705919023414,0.13794871749369209,]
    GammaD_vals = [0.003713824151740993,0.0018003233729030153,0.004649189861966477,0.003696667443054181,0.005984051188000989,]
    Gamma0_vals = [0.2992813979264598,0.1388823311208917,0.22773989336601214,0.06665249057227474,0.12701457197956775,]
    Delta0_vals = [0.02268698529528445,0.09565462806270328,0.09889586019545911,0.08844707512824711,0.09790801044618883,]

    radia_center = Nu_vals[2]

elif TEST_SET == 3:

    # GENERATE DETERMINISTIC TEST LINE SET #    FAR LINES

    nlines = 2

    Nu_vals = [2010.5460011333078,2125.5460011333078,]
    Sw_vals = [0.7485047977900731,0.4485047977900731]
    GammaD_vals = [0.004649189861966477,0.004649189861966477]
    Gamma0_vals = [0.22773989336601214,0.14773989336601214]
    Delta0_vals = [0.09889586019545911,0.09889586019545911]

    radia_center = Nu_vals[0]

elif TEST_SET == 4:

    # GENERATE DETERMINISTIC TEST LINE SET #    CLOSE LINES

    nlines = 2

    Nu_vals = [2010.5460011333078,2025.5460011333078,]
    #Sw_vals = [0.7485047977900731,0.4485047977900731]
    Sw_vals = [0.007485047977900731,0.4485047977900731]
    GammaD_vals = [0.004649189861966477,0.004649189861966477]
    Gamma0_vals = [0.22773989336601214,0.14773989336601214]
    Delta0_vals = [0.09889586019545911,0.09889586019545911]

    radia_center = Nu_vals[0]

elif TEST_SET == 5:

    # GENERATE DETERMINISTIC TEST LINE SET #

    nlines = 1

    Nu_vals = [2010.5460011333078,]
    Sw_vals = [0.7485047977900731,]
    GammaD_vals = [0.004649189861966477,]
    Gamma0_vals = [0.22773989336601214,]
    Delta0_vals = [0.09889586019545911,]

    radia_center = Nu_vals[0]

else:
    
    raise Exception('unknown test set number:',TEST_SET)


################################################################
# SAMPLE MULTIGRID CALCULATION FOR MULTIPLE LINES LINE PROFILE #
################################################################
# Calculate many line profiles on a new set of grids.

# set the range and step 
nu_start = 1900
nu_end = 2200
#nu_step = 0.01
nu_step = 0.05

# get the number of points in grids
npnts = int((nu_end-nu_start)/nu_step)

# set the number of test grids (can be tweaked)
ngrids = 4

# create empty grids
GRIDS = [np.zeros(npnts) for i in range(ngrids)]

# create step list for grids
NU_STEPS = [nu_step for i in range(ngrids)]

# create arbitrary radia that define the grid ranges (in cm-1)
#RADIA = []; rad0 = 10
#for i in range(ngrids):
#    RADIA.append(rad0)
#    rad0 += 10
RADIA = []; rad0 = 1.0
for i in range(ngrids):
    RADIA.append(rad0)
    rad0 += rad0

# set the line cutoff (in cm-1)
cutoff = 500

# calculate profile on the test set of grids
count = calc_profiles_multigrid(
    profile_func = profile_voigt,
    profile_centers = Nu_vals,
    profile_intensities = Sw_vals,
    profile_paramss = np.vstack([GammaD_vals,Gamma0_vals,Delta0_vals]).T,
    nu_start = nu_start,
    nu_steps = NU_STEPS,
    grids = GRIDS,
    radia = RADIA,
    cutoff = cutoff,
    DEBUG = False,
    OUTPUT = True,
)

print('nu_start:',nu_start)
print('nu_end:',nu_end)
print('Largest radius D:',RADIA[-1])
print('D+cutoff:',RADIA[-1]+cutoff)
print('Number of calls to line profile:',count)

# PLOT MULTIPLE GRIDS

plot_grids(
    nu_start = nu_start,
    nu_steps = NU_STEPS,
    grids = GRIDS,
    radia = RADIA,
    cutoff = cutoff,
    figsize = (17,15),
    logscale = True,
    xlim = (nu_start,nu_end),
    #xlim = (2000,2100),
    #xlim = (1970.75,1971.75),
    #xlim = (2130,2140),
    ylim = (5.0E-7,5),
    marker = '',
    linestyle = '-',
    DEBUG = False,
    separate_axes = True,
)

# PLOT ON A SINGLE GRID (ALL GRIDS ARE SUMMED UP INTO ONE)

plot_grids_sum(
    nu_start = nu_start,
    nu_steps = NU_STEPS,
    grids = GRIDS,
    radia = RADIA,
    cutoff = cutoff,
    #figsize = (17,10),
    figsize = (12,7),
    logscale = True,
    #logscale = False,
    #xlim = (nu_start,nu_end),
    #xlim = (2130,2140),
    #ylim = (5.0E-7,5),
    xlim = (1980.0,2025.0), ylim = (3.0E-5,2.0E-0),
    marker = '',
    linestyle = '-',
    color = 'black',
    outfile = 'lines_together.png',
)


##############################
# SETTING HIERARCHICAL GRIDS #
##############################

#h = 0.01 # step of the finest grid
h = 0.05 # step of the finest grid

T = 1 # cm-1, default
#T = 0.3 # cm-1
C = 2 # grid factor
#L = 4 # number of grids minus one; grids are rated from 0 to L, finest is 0
L = 3

D = C**L * T # outer range, cm-1

# set the number of test grids (can be tweaked)
ngrids = L+1

# generate grid-related arrays
NU_STEPS_,GRIDS_,GRID_CORRS_ = create_grids(ngrids,nu_start,nu_end,step=h)

# generate radia for splitting lines profiles between these grids
RADIA_ = np.zeros(ngrids)
for i in range(ngrids):
    rad = 2**i * T
    #rad = 3**i * T
    RADIA_[i] = rad

print('nu_start:',nu_start)
print('nu_end:',nu_end)
print('Largest radius D by formula:',D)
print('Largest radius D real value:',RADIA_[-1])
print('D+cutoff:',D+cutoff)
print('')

for i in range(ngrids):
    grid = GRIDS_[i]
    nu_step = NU_STEPS_[i]
    print('Grid number %d: %d points, %f step'%(i,len(grid),nu_step))

print('')

for i in range(ngrids-1):
    grid_corr = GRID_CORRS_[i]
    print('Grid correction number %d: %d points'%(i+1,len(grid_corr)))

# CALCULATE AND PLOT WAVENUMBER MESHES THAT CORRESPOND TO THE GRIDS IN EQ. (5)

plt.rcParams['figure.figsize'] = (17,7)

# turn off the annoying "offset" style for ticks
plt.ticklabel_format(style='plain', axis='x', useOffset=False)

nu_start_plot = 1998.799
nu_end_plot = 2000.020

COLORS = ['black','green','blue','red','magenta','purple','cyan','yellow']

for l,color in zip(range(L+1),COLORS):
    wngrid = np.arange(nu_start,nu_end,h*2**l)
    # plot grid on a given wavenumber interval for demonstration
    mask1 = wngrid>=nu_start_plot
    mask2 = wngrid<=nu_end_plot
    mask = np.logical_and(mask1,mask2)
    wngrid_ = wngrid[mask]
    pl.axhline(-l,color='black')
    pl.plot(wngrid_,np.full(len(wngrid_),-l),'o',color=color,markersize=10)
    ##debug
    #ind = np.flatnonzero(mask)
    #print(l,wngrid_[0],wngrid_[-1],wngrid[ind[0]-1],wngrid[ind[-1]+1])

pl.ylim(-L-0.8,0.8)
pl.xlim(nu_start_plot-h/3,nu_end_plot+h/3)

pl.xlabel('Waveumber / $cm^{-1}$')
pl.ylabel('Grid umber')

pl.yticks([0,-1,-2,-3,],[0,1,2,3])

pl.savefig('grid_scheme.png')

pl.show()

################################################
# CALCULATE LINE PROFILES ON HIERARCHICAL GRID #
################################################

# calculate profile on the test set of grids
count = calc_profiles_multigrid(
    profile_func = profile_voigt,
    profile_centers = Nu_vals,
    profile_intensities = Sw_vals,
    profile_paramss = np.vstack([GammaD_vals,Gamma0_vals,Delta0_vals]).T,
    nu_start = nu_start,
    nu_steps = NU_STEPS_,
    grids = GRIDS_,
    radia = RADIA_,
    cutoff = cutoff,
    #cutoff = 10, # debug
    grid_corrs = GRID_CORRS_,
    DEBUG = False,
    OUTPUT = True,
)

print('Number of calls to line profile:',count)

# PLOT ON MULTIPLE GRIDS

plot_grids(
    
    nu_start = nu_start,
    nu_steps = NU_STEPS_,
    
    grids = GRIDS_,
    
    radia = RADIA_,
    
    cutoff = cutoff,
    
    figsize = (17,10),
    
    logscale = True,
    
    #xlim = (nu_start,nu_end), # general view
    
    #xlim = (2000,2020), # one line,    
    #xlim = (2001.5,2003.5), ylim = (1.0E-4,3.0E-3), # left
    #xlim = (2018,2019), ylim = (1.0E-4,3.0E-3), # right
    
    #xlim = (radia_center-10,radia_center+10),
    #xlim = (radia_center-9,radia_center-7), ylim = (1.0E-3,1.0E-2),
    #xlim = (radia_center-4.2,radia_center-3.8), ylim = (1.0E-3,5.0E-1),

    # 1 line example
    #xlim = (radia_center-100,radia_center+100),
    #xlim = (radia_center-10,radia_center+10),
    #xlim = (1924,1925.5), ylim = (7.0E-6,1.0E-5), # left purple
    #xlim = (2002,2003), ylim = (1.0E-4,1.0E-3), # left purple-red
    #xlim = (2006,2007), ylim = (2.0E-3,4.0E-3), # left red-blue
    #xlim = (2008,2009), ylim = (6.0E-3,2.0E-2), # left blue-green
    #xlim = (2009.4,2009.7), ylim = (2.0E-2,1.0E-1), # left green-black (zero corr?)
    #xlim = (2011.4,2011.7), ylim = (3.0E-2,1.0E-1), # right black-green
    #xlim = (2012.3,2012.8), ylim = (1.0E-2,2.0E-2), # right green-blue
    #xlim = (2014.3,2014.8), ylim = (2.0E-3,5.0E-3), # right blue-red
    #xlim = (2018.0,2019.2), ylim = (5.0E-4,1.0E-3), # right red-purple
    #xlim = (2096,2097), ylim = (4.0E-6,1.0E-5), # right purple

    # 5 line example
    #xlim = (2148,2148.5), #ylim = (7.0E-6,8.0E-6),

    # 50 lines example
    #xlim = (2001,2003),

    # 2 lines example FAR
    #xlim = (1924,1925.5), #ylim = (7.0E-6,1.0E-5), # left purple

    # 2 lines example CLOSE
    #xlim = (2000.0,2050.0), #ylim = (7.0E-6,1.0E-5),

    # misc
    xlim = (1980.0,2025.0), ylim = (1.0E-6,2.0E-0),

    marker = '.',
    #linestyle = '-',

    show_radia = True,
    radia_center = radia_center,

    show_corrs = True,
    show_corr_vlines = True,
    grid_corrs = GRID_CORRS_,
    
    DEBUG=False,

    separate_axes = True,

    outfile = 'multigrid_separate.png'
)

# DO INTERPOLATION!

interpolation_chain(GRIDS_,GRID_CORRS_,DEBUG=True,step_algorithm=2)

# PLOT THE FIRST GRID

# plot equal grids result to compare
plot_grids_sum(
    nu_start = nu_start,
    nu_steps = NU_STEPS,
    grids = GRIDS,
    radia = RADIA,
    cutoff = cutoff,
    figsize = (17,10),
    logscale = True,
    marker = 'o',
    linestyle = '-',
    color='green',
)

# plot hierarchical result
wngrid = np.linspace(nu_start,nu_end,len(GRIDS_[0]))
pl.plot(wngrid,GRIDS_[0],'-',color='black')

pl.xlim((nu_start,nu_end)) # general view
#pl.xlim((2000,2020)) # one line
#pl.xlim((2025,2045)); pl.ylim((5.0E-4,2.0E-3))
#pl.xlim(radia_center-1,radia_center+1); pl.ylim((4.0E-2,2.0E-0))
#pl.xlim(radia_center-10,radia_center+10)
#pl.xlim(radia_center-100,radia_center+100)
#pl.xlim((2007.5,2008)); pl.ylim((5.0E-1,2.0E-0))
#pl.xlim((1920,1950)); pl.ylim((6.0E-6,2.0E-5))
#pl.xlim((1990,2030)); #pl.ylim((6.0E-6,2.0E-5))
#pl.xlim((2000,2005)); #pl.ylim((6.0E-6,2.0E-5))
#pl.xlim((2114,2116)); pl.ylim((2.5E-6,3.0E-6))

pl.yscale('log')
pl.grid(True)
pl.show()

# PLOT INTERPOLATION STEPS

plot_grids(
    
    nu_start = nu_start,
    nu_steps = NU_STEPS_,
    
    grids = GRIDS_,
    
    radia = RADIA_,
    
    cutoff = cutoff,
    
    figsize = (17,15),
    
    logscale = True,
    
    #xlim = (nu_start,nu_end), # general view
    
    #xlim = (2000,2020), # one line,    
    #xlim = (2001.5,2003.5), ylim = (1.0E-4,3.0E-3), # left
    #xlim = (2018,2019), ylim = (1.0E-4,3.0E-3), # right
    
    #xlim = (radia_center-10,radia_center+10),
    #xlim = (radia_center-9,radia_center-7), ylim = (1.0E-3,1.0E-2),
    #xlim = (radia_center-4.2,radia_center-3.8), ylim = (1.0E-3,5.0E-1),

    # 1 line example
    #xlim = (radia_center-100,radia_center+100),
    #xlim = (radia_center-10,radia_center+10),
    #xlim = (1924,1925.5), ylim = (7.0E-6,1.0E-5), # left purple
    #xlim = (2002,2003), ylim = (1.0E-4,1.0E-3), # left purple-red
    #xlim = (2006,2007), ylim = (2.0E-3,4.0E-3), # left red-blue
    #xlim = (2008,2009), ylim = (6.0E-3,2.0E-2), # left blue-green
    #xlim = (2009.4,2009.7), ylim = (2.0E-2,1.0E-1), # left green-black (zero corr?)
    #xlim = (2011.4,2011.7), ylim = (3.0E-2,1.0E-1), # right black-green
    #xlim = (2012.3,2012.8), ylim = (1.0E-2,2.0E-2), # right green-blue
    #xlim = (2014.3,2014.8), ylim = (2.0E-3,5.0E-3), # right blue-red
    #xlim = (2018.0,2019.2), ylim = (5.0E-4,1.0E-3), # right red-purple
    #xlim = (2096,2097), ylim = (4.0E-6,1.0E-5), # right purple

    # 5 line example
    #xlim = (2148,2148.5), #ylim = (7.0E-6,8.0E-6),

    # 50 lines example
    #xlim = (2001,2003),

    # 2 lines example FAR
    #xlim = (1924,1925.5), #ylim = (7.0E-6,1.0E-5), # left purple

    # 2 lines example CLOSE
    xlim = (2000.0,2050.0), #ylim = (7.0E-6,1.0E-5),
    #xlim = (2020.0,2025.0), #ylim = (7.0E-6,1.0E-5),

    marker = '.',
    #linestyle = '-',

    show_radia = True,
    radia_center = radia_center,

    show_corrs = True,
    show_corr_vlines = True,
    grid_corrs = GRID_CORRS_,
    
    DEBUG=False,

    separate_axes = True,
)
