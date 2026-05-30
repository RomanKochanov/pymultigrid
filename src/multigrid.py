"""
MULTIGRID RADIATIVE TRANSFER CALCULATOR
==========================================================================

Complete Python implementation based on the original algorythm by B. Fomin [1]
and partly on Fortran code by Mikhail Razumovskiy, Boris Fomin, and Denis Astanin [2]:

[1] Fomin BA. Effective interpolation technique for line-by-line calculations of radiation absorption in gases. 
    J Quant Spectrosc Radiat Transf 1995;53:663–9. https://doi.org/10.1016/0022-4073(95)00029-K.

[2] Razumovskiy M, Fomin B, Astanin D. MARFA: An effective line-by-line tool for calculating 
    molecular absorption in planetary atmospheres. 
    J Quant Spectrosc Radiat Transf 2025;346:109599. https://doi.org/10.1016/j.jqsrt.2025.109599.

Key Features:
-------------
1. Correct Voigt line shape normalisation (integral = 1 over all nu)
   -- GridState / LineGridCalc preserved for future PT-table integral work
   -- Flat-grid Voigt sum is the correct path for alpha(nu) spectra
2. High-resolution spectral calculations (5e-4 cm-1)
3. Multiple line shape functions (Voigt, Lorentz, Doppler)
5. HITRAN database support
6. TIPS (Total Internal Partition Sums) integration
7. Flexible atmospheric profiles
8. PT-table generation for radiative transfer codes
"""

import os
import sys
import numpy as np

from hapi import PROFILE_VOIGT

# PROFILES

def profile_voigt(nu,center,intensity,params):
    """ 
    Calculate profile in a single wavenumber point.
    
    Inputs:
        nu - current wavenumber to calculate on
        center - line center
        intensity - line intensity
        params - line profile parameters 1-d array
        
    The structure of params for the Voigt profile:
        params = [GammaD,Gamma0,Delta0],
        
        where GammaD - Doppler broadening
              Gamma - Lorentz broadening
              Delta - Line shift
    
    """
    GammaD = params[0]
    Gamma = params[1]
    Delta = params[2]
    wngrid = np.array([nu]) # NOT EFFICIENT!!!
    normalized_val = PROFILE_VOIGT(center,GammaD,Gamma,Delta,wngrid)[0]
    return intensity*normalized_val

# HELPER FUNCTIONS

def accumulate_grid(profile_func,profile_center,profile_intensity,profile_params,lower_bound_idx,upper_bound_idx,nu_start,nu_step,grid,DEBUG=True):
    """
    Take grid and it's properties (nu_start, nu_step), and add up ("accumulate") the profile values
    to the grid in the range [lower_bound_idx,upper_bound_idx).
    
    Lower index is included, upper index is not included.

    Inputs:
       profile_func - profile function
       profile_center - center of the line profile in cm-1
       profile_intensity - intensity of the line profile in cm/molec
       profile_params - array of the rest of the profile parameters (GammaD,Gamma0,Delta0)
       lower_bound_idx, upper_bound_idx - indexes that bound the grid area which will be accumulated
       nu_start, nu_step - start wavenumber of the grid, and grid step
       grid - array of grid values, can be non-zero

    The profile value is calculated as the following function call:

       profile_val = profile_func(nu,profile_center,profile_intensity,profile_params), 
          where nu is current wavenumber to calculat profile on

    Output: changed elements of the grid array
    """
    grid_length = len(grid)
    
    if lower_bound_idx>=upper_bound_idx: return 0 # return because the number of points to calculate is zero
    if lower_bound_idx>=grid_length: return 0 # return because the lower index is larger or equal than grid length
    if upper_bound_idx<=0: return 0 # return because the upper index is less or equan than zero

    if lower_bound_idx<0: lower_bound_idx = 0
    if upper_bound_idx>grid_length: upper_bound_idx = grid_length
    
    if DEBUG: print('DEBUG: accumulate_grid: profile_center:',profile_center)
    if DEBUG: print('DEBUG: accumulate_grid: profile_intensity:',profile_intensity)
    if DEBUG: print('DEBUG: accumulate_grid: profile_params:',profile_params)
    
    # get the starting point of the loop
    nu = nu_start + lower_bound_idx*nu_step
    if DEBUG: print('DEBUG: accumulate_grid: nu_start:',nu_start)
    if DEBUG: print('DEBUG: accumulate_grid: nu_step:',nu_step)
    if DEBUG: print('DEBUG: accumulate_grid: lower_bound_idx:',lower_bound_idx)
    if DEBUG: print('DEBUG: accumulate_grid: upper_bound_idx:',upper_bound_idx)
    if DEBUG: print('DEBUG: accumulate_grid: nu:',nu)

    # calculate profile values and add to the grid array
    if DEBUG: profile_val_sum = 0.0
    count = 0
    for i in range(lower_bound_idx,upper_bound_idx):
        profile_val = profile_func(nu,profile_center,profile_intensity,profile_params)
        count += 1
        # the following operation must be atomic!!!
        grid[i] += profile_val
        nu += nu_step
        if DEBUG: profile_val_sum+=profile_val

    if DEBUG: print('DEBUG: accumulate_grid: profile_val_sum:',profile_val_sum)

    return count # return number of calls to the profile function

def get_index_left(grid_length,nu_start,nu_step,value):
    """ calculate index of the left bound element of array """
    #return int((value-nu_start)/nu_step)
    return int((value-nu_start)/nu_step)+1

def get_index_right(grid_length,nu_start,nu_step,value):
    """ calculate index of the right bound element of array """
    #return int((value-nu_start)/nu_step)
    return int((value-nu_start)/nu_step)+1

def calc_left_wing(profile_func,profile_center,profile_intensity,profile_params,nu_start,nu_steps,grids,radia,cutoff,DEBUG=True):
    """
    Calculate left wing part, i.e. part of the grid which correspond 
    to the [profile_center-D-cutoff,profile_center-D] interval, where 
       D=radia[-1]  - outer bound of the most coarse grid area,
       cutoff - cutoff for the line wing that exceeds the main line interval [profile_center-D,profile_center+D]

    Inputs:
       profile_func - profile function
       profile_center - center of the line profile in cm-1
       profile_intensity - intensity of the line profile in cm/molec
       profile_params - array of the rest of the profile parameters (broadening,narrowing,correlation etc..)
       nu_start - start wavenumber of all grids
       nu_steps - steps of grids
       grids - list of grids (from finest to coarsest)
       grid - array of grid values, can be non-zero       
       radia - radia (outer bounds) of grids, relative to the profile center
       cutoff - see above
    """
    if DEBUG: print('=======================')
    if DEBUG: print('calc_left_wing')
    if DEBUG: print('=======================')
    
    if DEBUG: print('DEBUG: calc_left_wing: profile_center:',profile_center)
    if DEBUG: print('DEBUG: calc_left_wing: profile_intensity:',profile_intensity)
    if DEBUG: print('DEBUG: calc_left_wing: profile_params:',profile_params)
    if DEBUG: print('DEBUG: calc_left_wing: nu_start:',nu_start)
    if DEBUG: print('DEBUG: calc_left_wing: nu_steps:',nu_steps)
    if DEBUG: print('DEBUG: calc_left_wing: radia:',radia)
    if DEBUG: print('DEBUG: calc_left_wing: cutoff:',cutoff)
    
    # get the coarsest grid, its step, and length
    grid = grids[-1]
    nu_step = nu_steps[-1]
    grid_length = len(grid)
    if DEBUG: print('DEBUG: calc_left_wing: nu_step:',nu_step)
    if DEBUG: print('DEBUG: calc_left_wing: grid_length:',grid_length)

    # get outer bound for the main interval
    D = radia[-1]
    left_bound = profile_center - D
    if DEBUG: print('DEBUG: calc_left_wing: D:',D)
    if DEBUG: print('DEBUG: calc_left_wing: left_bound:',left_bound)

    # return if left wing is lower than nu_start
    if left_bound<nu_start: 
        if DEBUG: print('DEBUG: calc_left_wing: quitting because left_bound<nu_start')
        return

    # get cutoff value for the left wing
    cutoff_bound = left_bound - cutoff
    if DEBUG: print('DEBUG: calc_left_wing: cutoff_bound:',cutoff_bound)

    # get lower bound index
    #left_idx = get_index_left(grid_length,nu_start,nu_step,value=cutoff_bound)
    #lower_bound_idx = max(0,left_idx)
    #if DEBUG: print('DEBUG: calc_left_wing: left_idx:',left_idx)
    lower_bound_idx = get_index_left(grid_length,nu_start,nu_step,value=cutoff_bound)
    if DEBUG: print('DEBUG: calc_left_wing: lower_bound_idx:',lower_bound_idx)

    # get upper bound index
    #right_idx = get_index_right(grid_length,nu_start,nu_step,value=left_bound)
    #upper_bound_idx = min(grid_length-1,right_idx)
    #if DEBUG: print('DEBUG: calc_left_wing: right_idx:',right_idx)
    upper_bound_idx = get_index_right(grid_length,nu_start,nu_step,value=left_bound)
    if DEBUG: print('DEBUG: calc_left_wing: upper_bound_idx:',upper_bound_idx)

    # calculate profile on the selected part of the grid
    count = accumulate_grid(profile_func,profile_center,profile_intensity,profile_params,lower_bound_idx,upper_bound_idx,nu_start,nu_step,grid,DEBUG)    

    return count
    
def calc_right_wing(profile_func,profile_center,profile_intensity,profile_params,nu_start,nu_steps,grids,radia,cutoff,DEBUG=True):
    """
    Calculate right wing part, i.e. part of the grid which correspond 
    to the [profile_center+D,profile_center+D+cutoff] interval, where 
       D=radia[-1]  - outer bound of the most coarse grid area,
       cutoff - cutoff for the line wing that exceeds the main line interval [profile_center-D,profile_center+D]

    Inputs:
       profile_func - profile function
       profile_center - center of the line profile in cm-1
       profile_intensity - intensity of the line profile in cm/molec
       profile_params - array of the rest of the profile parameters (GammaD,Gamma0,Delta0)
       nu_start - start wavenumber of all grids
       nu_steps - steps of grids (from finest to coarsest)
       grids - list of grids
       grid - array of grid values, can be non-zero       
       radia - radia (outer bounds) of grids, relative to the profile center
       cutoff - see above
    """
    if DEBUG: print('=======================')
    if DEBUG: print('calc_right_wing')
    if DEBUG: print('=======================')
    
    if DEBUG: print('DEBUG: calc_right_wing: profile_center:',profile_center)
    if DEBUG: print('DEBUG: calc_right_wing: profile_intensity:',profile_intensity)
    if DEBUG: print('DEBUG: calc_right_wing: profile_params:',profile_params)
    if DEBUG: print('DEBUG: calc_right_wing: nu_start:',nu_start)
    if DEBUG: print('DEBUG: calc_right_wing: nu_steps:',nu_steps)
    if DEBUG: print('DEBUG: calc_right_wing: radia:',radia)
    if DEBUG: print('DEBUG: calc_right_wing: cutoff:',cutoff)
    
    # get the coarsest grid, its step, and length
    grid = grids[-1]
    nu_step = nu_steps[-1]
    grid_length = len(grid)
    if DEBUG: print('DEBUG: calc_right_wing: nu_step:',nu_step)
    if DEBUG: print('DEBUG: calc_right_wing: grid_length:',grid_length)

    # get outer bound for the main interval
    D = radia[-1]
    right_bound = profile_center + D
    if DEBUG: print('DEBUG: calc_right_wing: D:',D)
    if DEBUG: print('DEBUG: calc_right_wing: right_bound:',right_bound)

    # return if right wing is higher than nu_end
    nu_end = nu_start + nu_step*(grid_length-1)
    if right_bound>nu_end: 
        if DEBUG: print('DEBUG: calc_right_wing: quitting because right_bound>nu_end')
        return

    # get cutoff value for the left wing
    cutoff_bound = right_bound + cutoff
    if DEBUG: print('DEBUG: calc_right_wing: cutoff_bound:',cutoff_bound)

    # get lower bound index
    #left_idx = get_index_left(grid_length,nu_start,nu_step,value=right_bound)
    #lower_bound_idx = max(0,left_idx)
    #if DEBUG: print('DEBUG: calc_right_wing: left_idx:',left_idx)
    lower_bound_idx = get_index_left(grid_length,nu_start,nu_step,value=right_bound)
    if DEBUG: print('DEBUG: calc_right_wing: lower_bound_idx:',lower_bound_idx)

    # get upper bound index
    #right_idx = get_index_right(grid_length,nu_start,nu_step,value=cutoff_bound)
    #upper_bound_idx = min(grid_length-1,right_idx)
    #if DEBUG: print('DEBUG: calc_right_wing: right_idx:',right_idx)
    upper_bound_idx = get_index_right(grid_length,nu_start,nu_step,value=cutoff_bound)
    if DEBUG: print('DEBUG: calc_right_wing: upper_bound_idx:',upper_bound_idx)

    # calculate profile on the selected part of the grid
    count = accumulate_grid(profile_func,profile_center,profile_intensity,profile_params,lower_bound_idx,upper_bound_idx,nu_start,nu_step,grid,DEBUG)

    return count

def calc_center(profile_func,profile_center,profile_intensity,profile_params,nu_start,nu_steps,grids,radia,DEBUG=True):
    """
    Calculate center part, i.e. the main line interval [profile_center-D,profile_center+D], where
       D=radia[-1]  - outer bound of the most coarse grid area

    Inputs:
       profile_func - profile function
       profile_center - center of the line profile in cm-1
       profile_intensity - intensity of the line profile in cm/molec
       profile_params - array of the rest of the profile parameters (GammaD,Gamma0,Delta0)
       nu_start - start wavenumber of all grids
       nu_steps - steps of grids (from finest to coarsest)
       grids - list of grids
       grid - array of grid values, can be non-zero       
       radia - radia (outer bounds) of grids, relative to the profile center
    """
    if DEBUG: print('=======================')
    if DEBUG: print('calc_center')
    if DEBUG: print('=======================')
    
    if DEBUG: print('DEBUG: calc_center: profile_center:',profile_center)
    if DEBUG: print('DEBUG: calc_center: profile_intensity:',profile_intensity)
    if DEBUG: print('DEBUG: calc_center: profile_params:',profile_params)
    if DEBUG: print('DEBUG: calc_center: nu_start:',nu_start)
    if DEBUG: print('DEBUG: calc_center: nu_steps:',nu_steps)
    if DEBUG: print('DEBUG: calc_center: radia:',radia)    

    # Calculate nu_end from the most coarse grid. 
    # The reason of using coarsest grid is to avoid error accumulating.
    nu_step = nu_steps[-1]
    grid_length = len(grids[-1])
    nu_end = nu_start + nu_step*(grid_length-1)

    # Initialize line profile calls counter
    count = 0

    ###################################################################
    # Loop through ranges of the left side, starting from the center. #
    # Stop if the current range is lower than nu_start of the grid. ###
    ###################################################################
    if profile_center>nu_start:
        
        # initialize running variables
        radius_prev = 0
        igrid = 0

        # do a for loop towards left, starting from profile center
        for radius,nu_step,grid in zip(radia,nu_steps,grids):

            grid_length = len(grid)

            if DEBUG: print('DEBUG: calc_center/left: -----------GRID %d-----------'%igrid)
            if DEBUG: print('DEBUG: calc_center/left: radius:',radius)
            if DEBUG: print('DEBUG: calc_center/left: radius_prev:',radius_prev)
            if DEBUG: print('DEBUG: calc_center/left: nu_step:',nu_step)
            if DEBUG: print('DEBUG: calc_center/left: grid_length:',grid_length)
            if DEBUG: print('DEBUG: calc_center/left: nu_end:',nu_end)

            # get outer bound for the main interval
            left_bound_prev = profile_center-radius_prev # previous value for bound
            left_bound = profile_center-radius
            if DEBUG: print('DEBUG: calc_center/left: left_bound_prev:',left_bound_prev)
            if DEBUG: print('DEBUG: calc_center/left: left_bound:',left_bound)

            # Break if current range lies more left than the left bound of the grids (nu_start).
            # In this case there is no point to continue the loop because next intervals
            # are even further on the left side.
            if left_bound_prev<=nu_start: 
                if DEBUG: print('DEBUG: calc_center/left: break loop: left_bound_prev<=nu_start')
                break
        
            # get lower bound index
            #left_idx = get_index_left(grid_length,nu_start,nu_step,value=left_bound)
            #lower_bound_idx = max(0,left_idx)
            #if DEBUG: print('DEBUG: calc_center/left: left_idx:',left_idx)
            lower_bound_idx = get_index_left(grid_length,nu_start,nu_step,value=left_bound)
            if DEBUG: print('DEBUG: calc_center/left: lower_bound_idx:',lower_bound_idx)
        
            # get upper bound index
            #right_idx = get_index_right(grid_length,nu_start,nu_step,value=left_bound_prev)
            #upper_bound_idx = min(grid_length-1,right_idx)
            #if DEBUG: print('DEBUG: calc_center/left: right_idx:',right_idx)
            upper_bound_idx = get_index_right(grid_length,nu_start,nu_step,value=left_bound_prev)
            if DEBUG: print('DEBUG: calc_center/left: upper_bound_idx:',upper_bound_idx)
        
            # calculate profile on the selected part of the grid
            count += accumulate_grid(profile_func,profile_center,profile_intensity,profile_params,lower_bound_idx,upper_bound_idx,nu_start,nu_step,grid,DEBUG)    

            # next loop
            radius_prev = radius
            igrid += 1

    ####################################################################
    # Loop through ranges of the right side, starting from the center. #
    # Stop if the current range is higher than nu_end of the grid. #####
    ####################################################################
    if profile_center<=nu_end:
        
        # initialize running variables
        radius_prev = 0
        igrid = 0

        # do a for loop towards right, starting from profile center
        for radius,nu_step,grid in zip(radia,nu_steps,grids):

            grid_length = len(grid)

            if DEBUG: print('DEBUG: calc_center/right: -----------GRID %d-----------'%igrid)
            if DEBUG: print('DEBUG: calc_center/right: radius:',radius)
            if DEBUG: print('DEBUG: calc_center/right: radius_prev:',radius_prev)
            if DEBUG: print('DEBUG: calc_center/right: nu_step:',nu_step)
            if DEBUG: print('DEBUG: calc_center/right: grid_length:',grid_length)
            if DEBUG: print('DEBUG: calc_center/right: nu_end:',nu_end)
            
            # get outer bound for the main interval
            right_bound_prev = profile_center+radius_prev # previous value for bound
            right_bound = profile_center+radius
            if DEBUG: print('DEBUG: calc_center/right: right_bound_prev:',right_bound_prev)
            if DEBUG: print('DEBUG: calc_center/right: right_bound:',right_bound)

            # Break if current range lies more right than the right bound of the grids (nu_end).
            # In this case there is no point to continue the loop because next intervals
            # are even further on the right side.
            if right_bound_prev>nu_end: 
                if DEBUG: print('DEBUG: calc_center/right: break loop: right_bound_prev>nu_end')
                break

            # get lower bound index
            #left_idx = get_index_left(grid_length,nu_start,nu_step,value=left_bound_prev)
            #lower_bound_idx = max(0,left_idx)
            #if DEBUG: print('DEBUG: calc_center/right: left_idx:',left_idx)
            lower_bound_idx = get_index_left(grid_length,nu_start,nu_step,value=right_bound_prev)
            if DEBUG: print('DEBUG: calc_center/right: lower_bound_idx:',lower_bound_idx)
    
            # get upper bound index
            #right_idx = get_index_right(grid_length,nu_start,nu_step,value=right_bound)
            #upper_bound_idx = min(grid_length-1,right_idx)
            #if DEBUG: print('DEBUG: calc_center/right: right_idx:',right_idx)
            upper_bound_idx = get_index_right(grid_length,nu_start,nu_step,value=right_bound)
            if DEBUG: print('DEBUG: calc_center/right: right_bound_idx:',upper_bound_idx)
            
            # calculate profile on the selected part of the grid
            count = accumulate_grid(profile_func,profile_center,profile_intensity,profile_params,lower_bound_idx,upper_bound_idx,nu_start,nu_step,grid,DEBUG)    
    
            # next loop
            radius_prev = radius
            igrid += 1

    return count

def apply_correction_from_side(profile_func,profile_center,profile_intensity,profile_params,nu_start,bound_value,bound_index_coarse,nu_step_coarse,bound_index_fine,nu_step_fine,grid_corr,left=True,DEBUG=True):
    """
    Apply the interpolation correction for the grid bound where the coarse grid is on the right/left side.
    This correction is aimed to deal with the discontinuity that appear in the joint of two grid areas.
    The side determined by the boolean parameter "left".

    Inputs:
        profile_func - profile function
        profile_center - center of the line profile in cm-1
        profile_intensity - intensity of the line profile in cm/molec
        profile_params - array of the rest of the profile parameters (GammaD,Gamma0,Delta0)
        nu_start - start wavenumber of all grids
        bound_value - the exact value of the boundary separating two grids defined by the corresponding radius
        bound_index_coarse - the coarse grid index corresponding to the bound value
        nu_step_coarse - the step of the coarse grid
        bound_index_fine - the coarse grid index corresponding to the bound value
        nu_step_fine - the step of the coarse grid
        grid_corr - grid of corrections for intepolation from current coarse grid to finer grid
        left - treat side as left; if False, then right side is assumed

    ATTENTION: current implementation assumes that the coarse grid step is greater than 
               fine grid step by a factor of two!! 
               If grids have different relations between steps, than this function should be redone!
    """
    # TODO: IF THE STEP RADIO BETWEEN TWO GRIDS IS NOT 2X, MAKE A LOOP THROUGH ALL MIDPOINTS
    #       AND PROPERLY CALCULATE INDEX OF GRID_CORR ELEMENT

    # get length of the correction grid
    ngrid_corr = len(grid_corr)
    
    # calculate the index of this midpoint in the correction grid
    midpoint_index_corr = bound_index_coarse - 1

    # if midpoint index is out of bounds, return
    if midpoint_index_corr<0 or midpoint_index_corr>=ngrid_corr: return 0
    
    # calculate the mid point wavenumber in which the correction will be calculated
    midpoint_wavenumber = nu_start + (bound_index_coarse-1)*nu_step_coarse + nu_step_fine

    # if the correction less than zero, set it to zero; 
    # this will show that the [bound_index_coarse-1,bound_index_coarse] interval has discontinuity
    if grid_corr[midpoint_index_corr]<0:
        grid_corr[midpoint_index_corr] = 0.0

    # calculate the profile in midpoint if the midpoint is on the coarse grid side
    if left:
        if midpoint_wavenumber<bound_value:
            save_profile = True
        else:
            save_profile = False
    else:
        if midpoint_wavenumber>bound_value:
            save_profile = True
        else:
            save_profile = False

    if DEBUG: print('DEBUG: apply_correction_from_side: save_profile:',save_profile)

    count = 0    
    
    if save_profile:
        correction = profile_func(midpoint_wavenumber,profile_center,profile_intensity,profile_params)
        grid_corr[midpoint_index_corr] += correction
        if DEBUG: print('DEBUG: apply_correction_from_side: correction:',correction)
        count += 1
            
    # from left side
    #if midpoint<bound_value:
    #    grid_corr[midpoint_index_corr] += profile_func(midpoint_wavenumber,profile_center,profile_intensity,profile_params)

    return count
    
def calc_full_range_corr(profile_func,profile_center,profile_intensity,profile_params,nu_start,nu_steps,grids,radia,cutoff,grid_corrs,DEBUG=True):
    """
    Calculate full range, i.e. left+center+right parts, that is [profile_center-D-cutoff,profile_center+D+cutoff] line interval, where
       D=radia[-1] - outer bound of the most coarse grid area

    Inputs:
       profile_func - profile function
       profile_center - center of the line profile in cm-1
       profile_intensity - intensity of the line profile in cm/molec
       profile_params - array of the rest of the profile parameters (GammaD,Gamma0,Delta0)
       nu_start - start wavenumber of all grids
       nu_steps - steps of grids (from finest to coarsest)
       grids - list of grids
       grid - array of grid values, can be non-zero       
       radia - radia (outer bounds) of grids, relative to the profile center
       grid_corrs - grid correction arrays storing the boundary corrections helping to deal with discontinuities
    """
    if DEBUG: print('=======================')
    if DEBUG: print('calc_full_range_corr')
    if DEBUG: print('=======================')
    
    if DEBUG: print('DEBUG: calc_full_range_corr: profile_center:',profile_center)
    if DEBUG: print('DEBUG: calc_full_range_corr: profile_intensity:',profile_intensity)
    if DEBUG: print('DEBUG: calc_full_range_corr: profile_params:',profile_params)
    if DEBUG: print('DEBUG: calc_full_range_corr: nu_start:',nu_start)
    if DEBUG: print('DEBUG: calc_full_range_corr: nu_steps:',nu_steps)
    if DEBUG: print('DEBUG: calc_full_range_corr: radia:',radia)    

    # Calculate nu_end from the most coarse grid. 
    # The reason of using coarsest grid is to avoid error accumulating.
    nu_step = nu_steps[-1]
    grid_length = len(grids[-1])
    nu_end = nu_start + nu_step*(grid_length-1)

    # Get the number of grids
    ngrids = len(grids)

    # initialize call counter
    count = 0

    ###################################################################
    # Loop through ranges of the left side, starting from the center. #
    # Stop if the current range is lower than nu_start of the grid. ###
    ###################################################################
    if profile_center>nu_start:
        
        # initialize running variables
        radius_prev = 0

        # do a for loop towards left, starting from profile center
        for i in range(ngrids):

            # get attributes of current grid
            radius = radia[i]
            nu_step = nu_steps[i]
            grid = grids[i]

            # change radius for the last grid: include offset
            if i==ngrids-1: radius = radius+cutoff

            grid_length = len(grid)

            if DEBUG: print('DEBUG: calc_full_range_corr/left: -----------GRID %d-----------'%i)
            if DEBUG: print('DEBUG: calc_full_range_corr/left: radius:',radius)
            if DEBUG: print('DEBUG: calc_full_range_corr/left: radius_prev:',radius_prev)
            if DEBUG: print('DEBUG: calc_full_range_corr/left: nu_step:',nu_step)
            if DEBUG: print('DEBUG: calc_full_range_corr/left: grid_length:',grid_length)
            if DEBUG: print('DEBUG: calc_full_range_corr/left: nu_end:',nu_end)

            # get outer bound for the main interval
            left_bound_prev = profile_center-radius_prev # previous value for bound
            left_bound = profile_center-radius
            if DEBUG: print('DEBUG: calc_full_range_corr/left: left_bound_prev:',left_bound_prev)
            if DEBUG: print('DEBUG: calc_full_range_corr/left: left_bound:',left_bound)

            # Break if current range lies more left than the left bound of the grids (nu_start).
            # In this case there is no point to continue the loop because next intervals
            # are even further on the left side.
            if left_bound_prev<=nu_start: 
                if DEBUG: print('DEBUG: calc_full_range_corr/left: break loop: left_bound_prev<=nu_start')
                break
        
            # get lower bound index
            #left_idx = get_index_left(grid_length,nu_start,nu_step,value=left_bound)
            #lower_bound_idx = max(0,left_idx)
            #if DEBUG: print('DEBUG: calc_center/left: left_idx:',left_idx)
            lower_bound_idx = get_index_left(grid_length,nu_start,nu_step,value=left_bound)
            if DEBUG: print('DEBUG: calc_full_range_corr/left: lower_bound_idx:',lower_bound_idx)
        
            # get upper bound index
            #right_idx = get_index_right(grid_length,nu_start,nu_step,value=left_bound_prev)
            #upper_bound_idx = min(grid_length-1,right_idx)
            #if DEBUG: print('DEBUG: calc_center/left: right_idx:',right_idx)
            upper_bound_idx = get_index_right(grid_length,nu_start,nu_step,value=left_bound_prev)
            if DEBUG: print('DEBUG: calc_full_range_corr/left: upper_bound_idx:',upper_bound_idx)
        
            # calculate profile on the selected part of the grid
            count += accumulate_grid(profile_func,profile_center,profile_intensity,profile_params,lower_bound_idx,upper_bound_idx,nu_start,nu_step,grid,DEBUG)    

            # save the interpolation correction for the joint of current (i) and previous (i-1) grids, LEFT SIDE COARSE
            if i>0: 
                count += apply_correction_from_side(
                    profile_func,profile_center,profile_intensity,profile_params,nu_start,
                    bound_value = left_bound_prev,
                    bound_index_coarse = upper_bound_idx,
                    nu_step_coarse = nu_step,
                    bound_index_fine = -1, # not used so far
                    nu_step_fine = nu_steps[i-1],
                    grid_corr = grid_corrs[i-1],
                    left = True,
                    DEBUG = DEBUG,
                )
            
            # next loop
            radius_prev = radius

        # save the interpolation correction for the opposite end of the most coarse grid area, RIGHT SIDE COARSE
        count += apply_correction_from_side(
            profile_func,profile_center,profile_intensity,profile_params,nu_start,
            bound_value = left_bound,
            bound_index_coarse = lower_bound_idx,
            nu_step_coarse = nu_step,
            bound_index_fine = -1, # not used so far
            nu_step_fine = nu_steps[i-1],
            grid_corr = grid_corrs[i-1],
            left = False,
            DEBUG = DEBUG,
        )

        # save the interpolation correction for the finer grid to compensate the line break, RIGHT SIDE FINER;
        # do it only in case if the finer grid will be interpolated, i.e. if number of grids >=3, or i-1>0
        if i-1>0:
            # get step of the finer grid
            nu_step = nu_steps[i-1]
            # get length of the finer grid
            grid_length = len(grids[i-1])
            # get index for this lower bound in finer grid
            lower_bound_idx = get_index_left(grid_length,nu_start,nu_step,value=left_bound)
            # apply correction
            count += apply_correction_from_side(
                profile_func,profile_center,profile_intensity,profile_params,nu_start,
                bound_value = left_bound,
                bound_index_coarse = lower_bound_idx,
                nu_step_coarse = nu_step,
                bound_index_fine = -1, # not used so far
                nu_step_fine = nu_steps[i-2],
                grid_corr = grid_corrs[i-2],
                left = False,
                DEBUG = DEBUG,
            )

    ####################################################################
    # Loop through ranges of the right side, starting from the center. #
    # Stop if the current range is higher than nu_end of the grid. #####
    ####################################################################
    if profile_center<=nu_end:
        
        # initialize running variables
        radius_prev = 0
        igrid = 0

        # do a for loop towards right, starting from profile center
        for i in range(ngrids):

            # get attributes of current grid
            radius = radia[i]
            nu_step = nu_steps[i]
            grid = grids[i]

            # change radius for the last grid: include offset
            if i==ngrids-1: radius = radius+cutoff            

            grid_length = len(grid)

            if DEBUG: print('DEBUG: calc_full_range_corr/right: -----------GRID %d-----------'%i)
            if DEBUG: print('DEBUG: calc_full_range_corr/right: radius:',radius)
            if DEBUG: print('DEBUG: calc_full_range_corr/right: radius_prev:',radius_prev)
            if DEBUG: print('DEBUG: calc_full_range_corr/right: nu_step:',nu_step)
            if DEBUG: print('DEBUG: calc_full_range_corr/right: grid_length:',grid_length)
            if DEBUG: print('DEBUG: calc_full_range_corr/right: nu_end:',nu_end)
            
            # get outer bound for the main interval
            right_bound_prev = profile_center+radius_prev # previous value for bound
            right_bound = profile_center+radius
            if DEBUG: print('DEBUG: calc_full_range_corr/right: right_bound_prev:',right_bound_prev)
            if DEBUG: print('DEBUG: calc_full_range_corr/right: right_bound:',right_bound)

            # Break if current range lies more right than the right bound of the grids (nu_end).
            # In this case there is no point to continue the loop because next intervals
            # are even further on the right side.
            if right_bound_prev>nu_end: 
                if DEBUG: print('DEBUG: calc_full_range_corr/right: break loop: right_bound_prev>nu_end')
                break

            # get lower bound index
            #left_idx = get_index_left(grid_length,nu_start,nu_step,value=left_bound_prev)
            #lower_bound_idx = max(0,left_idx)
            #if DEBUG: print('DEBUG: calc_center/right: left_idx:',left_idx)
            lower_bound_idx = get_index_left(grid_length,nu_start,nu_step,value=right_bound_prev)
            if DEBUG: print('DEBUG: calc_full_range_corr/right: lower_bound_idx:',lower_bound_idx)
    
            # get upper bound index
            #right_idx = get_index_right(grid_length,nu_start,nu_step,value=right_bound)
            #upper_bound_idx = min(grid_length-1,right_idx)
            #if DEBUG: print('DEBUG: calc_center/right: right_idx:',right_idx)
            upper_bound_idx = get_index_right(grid_length,nu_start,nu_step,value=right_bound)
            if DEBUG: print('DEBUG: calc_full_range_corr/right: right_bound_idx:',upper_bound_idx)
            
            # calculate profile on the selected part of the grid
            count += accumulate_grid(profile_func,profile_center,profile_intensity,profile_params,lower_bound_idx,upper_bound_idx,nu_start,nu_step,grid,DEBUG)    

            # save the interpolation correction for the joint of current (i) and previous (i-1) grids, RIGHT SIDE COARSE
            if i>0: 
                count += apply_correction_from_side(
                    profile_func,profile_center,profile_intensity,profile_params,nu_start,
                    bound_value = right_bound_prev,
                    bound_index_coarse = lower_bound_idx,
                    nu_step_coarse = nu_step,
                    bound_index_fine = -1, # not used so far
                    nu_step_fine = nu_steps[i-1],
                    grid_corr = grid_corrs[i-1],
                    left = False,
                    DEBUG = DEBUG,
                )
            
            # next loop
            radius_prev = radius

        # save the interpolation correction for the opposite end of the most coarse grid area, LEFT SIDE COARSE
        count += apply_correction_from_side(
            profile_func,profile_center,profile_intensity,profile_params,nu_start,
            bound_value = right_bound,
            bound_index_coarse = upper_bound_idx,
            nu_step_coarse = nu_step,
            bound_index_fine = -1, # not used so far
            nu_step_fine = nu_steps[i-1],
            grid_corr = grid_corrs[i-1],
            left = True,
            DEBUG = DEBUG,
        )

        # save the interpolation correction for the finer grid to compensate the line break, LEFT SIDE FINER;
        # do it only in case if the finer grid will be interpolated, i.e. if number of grids >=3, or i-1>0
        if i-1>0:
            # get step of the finer grid
            nu_step = nu_steps[i-1]
            # get length of the finer grid
            grid_length = len(grids[i-1])
            # get index for this lower bound in finer grid
            upper_bound_idx = get_index_right(grid_length,nu_start,nu_step,value=right_bound)
            # apply correction
            count += apply_correction_from_side(
                profile_func,profile_center,profile_intensity,profile_params,nu_start,
                bound_value = right_bound,
                bound_index_coarse = upper_bound_idx,
                nu_step_coarse = nu_step,
                bound_index_fine = -1, # not used so far
                nu_step_fine = nu_steps[i-2],
                grid_corr = grid_corrs[i-2],
                left = True,
                DEBUG = DEBUG,
            )

    return count

def calc_profile_multigrid(profile_func,profile_center,profile_intensity,profile_params,nu_start,nu_steps,grids,radia,cutoff,grid_corrs=None,DEBUG=True):
    """ 
    Calculate line profile on the whole range [profile_center-D-cutoff,profile_center+D+cutoff], where
       D=radia[-1]  - outer bound of the most coarse grid area

    Inputs:
       profile_func - profile function
       profile_center - center of the line profile in cm-1
       profile_intensity - intensity of the line profile in cm/molec
       profile_params - array of the rest of the profile parameters (GammaD,Gamma0,Delta0)
       nu_start - start wavenumber of all grids
       nu_steps - steps of grids (from finest to coarsest)
       grids - list of grids
       grid - array of grid values, can be non-zero       
       radia - radia (outer bounds) of grids, relative to the profile center
       cutoff - cutoff for the line wing that exceeds the main line interval [profile_center-D,profile_center+D]
       grid_corrs - grid correction arrays storing the boundary corrections helping to deal with discontinuities
    """
    count = 0
    if not grid_corrs:
        # calculate left wing, right wing, and center
        count += calc_left_wing(profile_func,profile_center,profile_intensity,profile_params,nu_start,nu_steps,grids,radia,cutoff,DEBUG)
        count += calc_right_wing(profile_func,profile_center,profile_intensity,profile_params,nu_start,nu_steps,grids,radia,cutoff,DEBUG)
        count += calc_center(profile_func,profile_center,profile_intensity,profile_params,nu_start,nu_steps,grids,radia,DEBUG)
    else:
        # caculate full range 
        count += calc_full_range_corr(profile_func,profile_center,profile_intensity,profile_params,nu_start,nu_steps,grids,radia,cutoff,grid_corrs,DEBUG)
    return count

def calc_profiles_multigrid(profile_func,profile_centers,profile_intensities,profile_paramss,nu_start,nu_steps,grids,radia,cutoff,grid_corrs=None,DEBUG=True,OUTPUT=True):
    """ calculate multiple profiles, where profile_centers, profile_intensitys, and profile_paramss are arrays storing line parameters """
    nlines = len(profile_centers)
    count = 0
    for i in range(nlines):
        profile_center = profile_centers[i]
        profile_intensity = profile_intensities[i]
        profile_params = profile_paramss[i]
        if OUTPUT: print('calculating line (%d/%d):'%(i+1,nlines),profile_center,profile_intensity,list(profile_params))
        count += calc_profile_multigrid(profile_func,profile_center,profile_intensity,profile_params,nu_start,nu_steps,grids,radia,cutoff,grid_corrs,DEBUG)
    return count

def interpolation_step_3pnt_simple(grid_coarse,grid_fine,grid_corr,DEBUG=True):
    """ 
    Perform interpolation step from coarser to finer grid using simple 3-point Lagrange interpolation.
    The result will be added to the finer grid.

    ATTENTION: coarse and fine grid must satisfy the following condition:
       len(grid_fine) = 2*len(grid_coarse)-1
    """    
    ngrid_coarse = len(grid_coarse)
    ngrid_fine = len(grid_fine)

    # check if the grid conditions are met
    #assert ngrid_fine == 2*ngrid_coarse-1, 'grid mismatch'

    if DEBUG: print('DEBUG: interpolation_step_3pnt_simple: ngrid_coarse:',ngrid_coarse)
    if DEBUG: print('DEBUG: interpolation_step_3pnt_simple: ngrid_fine:',ngrid_fine)

    # loop through the fine grid, by groups of four points
    m = 0
    while m<ngrid_fine:

        # coarse indexes and values
        i = int(m/2)
        ip1 = i+1
        ip2 = i+2
        coarse_val_i = grid_coarse[i]
        coarse_val_ip1 = grid_coarse[ip1] if ip1<ngrid_coarse else 0
        coarse_val_ip2 = grid_coarse[ip2] if ip2<ngrid_coarse else 0
        
        # left point 
        grid_fine[m] += grid_coarse[i]

        # left mid point
        if m+1>=ngrid_fine: break
        grid_fine[m+1] += 0.375*coarse_val_i + 0.75*coarse_val_ip1 - 0.125*coarse_val_ip2
        #grid_fine[m+1] += 0.5*(coarse_val_i + coarse_val_ip1)
        #interp = 0.375*coarse_val_i + 0.75*coarse_val_ip1 - 0.125*coarse_val_ip2
        #if interp<coarse_val_ip2 or interp<coarse_val_ip1:
        #    grid_fine[m+1] += 0.5*(coarse_val_ip2+coarse_val_ip1)
        #else:
        #    grid_fine[m+1] += interp

        # center point
        #if m+2>=ngrid_fine: break
        grid_fine[m+2] += grid_coarse[i+1]

        # right mid point
        if m+3>=ngrid_fine: break
        grid_fine[m+3] += -0.125*coarse_val_i + 0.75*coarse_val_ip1 + 0.375*coarse_val_ip2
        #grid_fine[m+3] += 0.5*(coarse_val_ip1 + coarse_val_ip2)
        #interp = -0.125*coarse_val_i + 0.75*coarse_val_ip1 + 0.375*coarse_val_ip2
        #if interp<coarse_val_i or interp<coarse_val_ip1:
        #    grid_fine[m+3] += 0.5*(coarse_val_i+coarse_val_ip1)
        #else:
        #    grid_fine[m+3] += interp        

        # right point
        #grid_fine(m+4) += grid_coarse[i+2]
        # calculated on the next iteration as grid_fine[m]

        # next iteration
        m += 4

    if DEBUG: print('DEBUG: interpolation_step_3pnt_simple: m final:',m)

def interpolation_step_3pnt_corr(grid_coarse,grid_fine,grid_corr,DEBUG=True):
    """ 
    Perform interpolation step from coarser to finer grid using simple 3-point Lagrange interpolation
    using the correction grid for smoother interpolation.
    The result will be added to the finer grid.

    This algorithm finds the areas of smoothness, i.e. areas that don't have discontinuities between 
    any neighbour points.

    ATTENTION: coarse and fine grid must satisfy the following condition:
       len(grid_fine) = 2*len(grid_coarse)-1
    """
    # get length of the coarse grid
    ngrid_coarse = len(grid_coarse)
    
    # initialize two bound indexes for the range of smoothness
    i_lower = 0; i_upper = 0
    while True:

        # scan grid to find max range of smoothness; 
        # the grid interval of two nearby points is smooth if the corresponding grid_corr midpoint has contains a negative value
        while i_upper<ngrid_coarse-1 and grid_corr[i_upper]<0:
            i_upper += 1

        # loop through the points of the smoothness range; move i_lower forward
        while i_lower<i_upper:

            # get fine grid index of the lower point
            m = i_lower*2

            # get the max interpolation order 
            if i_lower<i_upper-1:
                # can take three points, perform three-point quadratic Lagrange interpolation
                    
                # get coarse indexes and values
                i = i_lower
                ip1 = i+1
                ip2 = i+2
                coarse_val_i = grid_coarse[i]
                coarse_val_ip1 = grid_coarse[ip1]
                coarse_val_ip2 = grid_coarse[ip2]
                    
                # left point 
                grid_fine[m] += grid_coarse[i]
            
                # left mid point
                grid_fine[m+1] += 0.375*coarse_val_i + 0.75*coarse_val_ip1 - 0.125*coarse_val_ip2
            
                # center point
                grid_fine[m+2] += grid_coarse[ip1]
            
                # right mid point
                grid_fine[m+3] += -0.125*coarse_val_i + 0.75*coarse_val_ip1 + 0.375*coarse_val_ip2

                # next iteration
                i_lower += 2
                                                    
            else:
                # can take only two points, perform simple linear two-point interpolation once and quit from loop

                # get coarse indexes and values
                i = i_lower
                ip1 = i+1
                coarse_val_i = grid_coarse[i]
                coarse_val_ip1 = grid_coarse[ip1]
                    
                # left point 
                grid_fine[m] += grid_coarse[i]
            
                # left mid point
                grid_fine[m+1] += 0.5*(coarse_val_i + coarse_val_ip1)
            
                # next iteration
                i_lower += 1

        # the rest part of the loop works with the grid intervals containing discontinuity

        # get fine grid index of the lower point 
        m = i_lower*2

        # set the fine grid value for i_lower
        grid_fine[m] += grid_coarse[i_lower]

        # if end of the grid, then finish loop
        if i_lower>=ngrid_coarse-1: break

        # if this is not the end of the grid, then 
        # add the correction midpoint to the next fine grid point and go to the next iteration
        grid_fine[m+1] += grid_corr[i_lower]

        # go to next iteration
        i_lower += 1
        i_upper = i_lower

def interpolation_chain(grids,grid_corrs,DEBUG=True,step_algorithm=1):
    """ 
    Perform chain interpolation using simple 3-point Lagrange method.
    The overall result will be added to the finest grid.
    """
    for i in range(len(grids)-1,0,-1):
        grid_coarse = grids[i]
        grid_fine = grids[i-1]
        grid_corr = grid_corrs[i-1]
        if step_algorithm==1:
            interpolation_step_3pnt_simple(grid_coarse,grid_fine,grid_corr,DEBUG)
        elif step_algorithm==2:
            interpolation_step_3pnt_corr(grid_coarse,grid_fine,grid_corr,DEBUG)
        else:
            raise Exception('unknown step algorithm code:',step_algorithm)

def create_grids(ngrids,nu_start,nu_end,step):
    """ 
    Create aux arrays based on the task input parameters 
    
    Inputs: 
    
        ngrids - number of grids
        nu_start - first wavenumber of the grid
        nu_end - last wavenumber of the grid
        step - step of the finest grid
        
    Outputs:
    
        nu_steps - array of wavenumber steps (ngrids)
        grids - list of the grid arrays (ngrids)
        grids_corrs - list of the grid correction arrays (ngrids-1)
        
    """    
    h = step # step
    C = 2 # grid factor

    # generate nu steps
    nu_steps = np.zeros(ngrids)
    for i in range(ngrids):
        nu_step = C**i * h
        nu_steps[i] = nu_step

    # generate grids 
    grids = []
    for i in range(ngrids):
        nu_step = nu_steps[i]
        npnts = int((nu_end-nu_start)/nu_step)+1
        grid = np.zeros(npnts)
        grids.append(grid)

    # Generate grid corrections.
    # Number of grid corrections should be equal to the number of interpolation steps (ngrids-1).
    # The i-th grid correction corresponds to the joint of i-th and (i-1)-th grids, i=[1,ngrids-1].
    # Size of i-th grid correction equals size of i-th grid minus one.
    # Grid corrections initialized by an infinitesimal negative values ("minus zero").
    grids_corrs = []
    for i in range(1,ngrids):
        npnts = len(grids[i])-1
        grid_corr = np.full(npnts,-1.0E-15) # "minus zero"
        grids_corrs.append(grid_corr)
    
    return nu_steps, grids, grids_corrs    

def clear_grids(grids):
    """ clear grids for the next usage """
    for grid in grids:
        grid[:] = 0.0

def nanify_grids(grids):
    """ set the zero values to NaN: useful when plotting grids """
    grids = [grid.copy() for grid in grids]
    for grid in grids:
        mask = grid==0
        grid[mask] = np.nan
    return grids
