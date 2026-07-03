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

import numpy as np

from numba import prange

from numba import boolean, float64, int32, njit, uint32, void
from numba.types import FunctionType, ListType, Tuple
from numba.typed import List

NUMBA_FASTMATH = True
NUMBA_CACHE = True

FLOAT64_1D = float64[:]
FLOAT64_2D = float64[:,::1]
INT32_1D = int32[:]
INT32_2D = int32[:, :]
UINT32_1D = uint32[:]
GRID_LIST = ListType(FLOAT64_2D)
PROFILE_FUNC = FunctionType(float64(float64, float64, float64, FLOAT64_1D))
CALC_PARAMS_FUNC = FunctionType(
    Tuple((float64, float64, float64[:]))(
        float64,
        float64,
        float64,
        float64,
        FLOAT64_1D,
        INT32_1D,
        uint32,
        uint32,
        INT32_2D,
        FLOAT64_1D,
        FLOAT64_1D,
        float64,
    )
)

################################
# ATOMIC OPERATIONS WORKAROUND #
################################

import numba

import warnings
from functools import wraps
from threading import Lock

from numba.core.extending import intrinsic
from numba import types
from numba.core import cgutils
from numba.core.typing.arraydecl import get_array_index_type
from numba.extending import lower_builtin, type_callable
from numba.np.arrayobj import basic_indexing, make_array, normalize_indices

def atomic_rmw(context, builder, op, arrayty, val, ptr):
    assert arrayty.aligned  # We probably have to have aligned arrays.
    dataval = context.get_value_as_data(builder, arrayty.dtype, val)
    return builder.atomic_rmw(op, ptr, dataval, "monotonic")

# The global lock used to protect atomic operations when called from python code in DISABLE_JIT mode.
_global_atomics_lock = Lock()

if numba.config.DISABLE_JIT:
    warnings.warn(
        "Atomic operations are not fully atomic when DISABLE_JIT is set. Only use DISABLE_JIT for testing "
        "and debugging."
    )

def declare_atomic_array_op(iop, uop, fop):

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with _global_atomics_lock:
                func(*args, **kwargs)

        @type_callable(wrapper)
        def func_type(context):
            def typer(ary, idx, val):
                out = get_array_index_type(ary, idx)
                if out is not None:
                    res = out.result
                    if context.can_convert(val, res):
                        return res
                return None

            return typer

        _ = func_type

        @lower_builtin(wrapper, types.Buffer, types.Any, types.Any)
        def func_impl(context, builder, sig, args):
            """
            array[a] = scalar_or_array
            array[a,..,b] = scalar_or_array
            """
            aryty, idxty, valty = sig.args
            ary, idx, val = args

            if isinstance(idxty, types.BaseTuple):
                index_types = idxty.types
                indices = cgutils.unpack_tuple(builder, idx, count=len(idxty))
            else:
                index_types = (idxty,)
                indices = (idx,)

            ary = make_array(aryty)(context, builder, ary)

            # First try basic indexing to see if a single array location is denoted.
            index_types, indices = normalize_indices(
                context, builder, index_types, indices
            )
            dataptr, shapes, _strides = basic_indexing(
                context,
                builder,
                aryty,
                ary,
                index_types,
                indices,
                boundscheck=context.enable_boundscheck,
            )
            if shapes:
                raise NotImplementedError("Complex shapes are not supported")

            # Store source value at the given location
            val = context.cast(builder, val, valty, aryty.dtype)
            op = None
            if isinstance(aryty.dtype, types.Integer) and aryty.dtype.signed:
                op = iop
            elif isinstance(aryty.dtype, types.Integer) and not aryty.dtype.signed:
                op = uop
            elif isinstance(aryty.dtype, types.Float):
                op = fop
            if op is None:
                raise TypeError("Atomic operation not supported on " + str(aryty))
            return atomic_rmw(context, builder, op, aryty, val, dataptr)

        _ = func_impl

        return wrapper

    return decorator

@declare_atomic_array_op("add", "add", "fadd")
def atomic_add(ary, i, v):
    orig = ary[i]
    ary[i] += v
    return orig

###################################
# MULTIGRID CALCULATION FUNCTIONS #
###################################

@njit(   uint32    (PROFILE_FUNC,        float64,           float64,     FLOAT64_1D,          uint32,          uint32,  float64, float64, FLOAT64_2D, boolean     ),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def accumulate_grid(profile_func, profile_center, profile_intensity, profile_params, lower_bound_idx, upper_bound_idx, nu_start, nu_step,         grid,   DEBUG=True):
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
       grid - grid represented by the two-dimensional array (see below)

    Expanded grid representation:

     <-h-> <-h-> <-h-> <-h-> <-h-> <-h-> <-h-> <-h->
    A1----------B1----------C1----------D1----------|      (left parts)
    |           |           |           |           |
    |-----A2----|-----B2----|-----C2----|-----D2----|      (center parts)
    |           |           |           |           |
    |-----------A3----------B3----------C3----------D3     (right parts)
    
    i=0         i=1         i=2         i=3         i=4    (indexes)

    Collapsed grid representation (for plotting):

                B1          C1          D1
    A1----A2----A3----B2----B3----C2----C3----D2----D3

    grid = [
        (A1, A2, A3),
        (B1, B2, B3),
        (C1, C2, C3),
        (D1, D2, D3),
    ]

    ATTENTION: index here is not index of the resulting grid, but rather index of 
               a grid continuity sections (A1,A2,A3), (B1,B2,B3), etc...

    The grid step is equal to the distance between (A1,A2), or (A2,A3), etc...

    The profile value is calculated as the following function call:

       profile_val = profile_func(nu,profile_center,profile_intensity,profile_params), 
          where nu is current wavenumber to calculate profile on.

    Output: changed elements of the grid array
    """
    number_of_sections = len(grid)
    
    if lower_bound_idx>=upper_bound_idx: return 0 # return because the number of points to calculate is zero
    if lower_bound_idx>=number_of_sections: return 0 # return because the lower index is larger or equal than grid length
    if upper_bound_idx<=0: return 0 # return because the upper index is less or equan than zero

    if lower_bound_idx<0: lower_bound_idx = 0
    if upper_bound_idx>number_of_sections: upper_bound_idx = number_of_sections
    
    if DEBUG: print('DEBUG: accumulate_grid: profile_center:',profile_center)
    if DEBUG: print('DEBUG: accumulate_grid: profile_intensity:',profile_intensity)
    if DEBUG: print('DEBUG: accumulate_grid: profile_params:',profile_params)

    # get section step
    section_step = 2*nu_step
    
    # get the starting point of the loop
    nu = nu_start + lower_bound_idx*section_step
    if DEBUG: print('DEBUG: accumulate_grid: nu_start:',nu_start)
    if DEBUG: print('DEBUG: accumulate_grid: nu_step:',nu_step)
    if DEBUG: print('DEBUG: accumulate_grid: section_step:',section_step)
    if DEBUG: print('DEBUG: accumulate_grid: lower_bound_idx:',lower_bound_idx)
    if DEBUG: print('DEBUG: accumulate_grid: upper_bound_idx:',upper_bound_idx)
    if DEBUG: print('DEBUG: accumulate_grid: nu:',nu)

    # calculate profile values and add to the grid array
    if DEBUG: profile_val_sum = 0.0
    count = 0

    # calculate initial profile value
    right = profile_func(nu,profile_center,profile_intensity,profile_params); count += 1

    # do a loop over grid continuity sections
    for i in range(lower_bound_idx,upper_bound_idx):
        # calculate the rest of the parts
        left = right
        center = profile_func(nu+nu_step,profile_center,profile_intensity,profile_params); count += 1
        right = profile_func(nu+section_step,profile_center,profile_intensity,profile_params); count += 1
        # add parts to the grid: operations must be atomic!!!
        #grid[i][0] += left
        #grid[i][1] += center
        #grid[i][2] += right
        atomic_add(grid,(i,0),left)
        atomic_add(grid,(i,1),center)
        atomic_add(grid,(i,2),right)
        # move to the next iteration
        nu += section_step
        if DEBUG: profile_val_sum += left+center+right
        
    if DEBUG: print('DEBUG: accumulate_grid: profile_val_sum:',profile_val_sum)

    return count # return number of calls to the profile function

@njit(   uint32           (float64, float64, float64), 
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def get_section_index_left(nu_start, nu_step, value):
    """ calculate index of the left bound section of grid """
    idx = int((value-nu_start)/(2*nu_step))
    if idx < 0:
        return 0
    return idx

@njit(   uint32            (float64, float64, float64), 
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def get_section_index_right(nu_start, nu_step, value):
    """ calculate index of the right bound section of grid """
    idx = int((value-nu_start)/(2*nu_step)) + 1
    if idx < 0:
        return 0
    return idx

@njit(   uint32           (PROFILE_FUNC,        float64,           float64,     FLOAT64_1D,  float64, FLOAT64_1D, GRID_LIST, FLOAT64_1D, boolean   ),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def calc_profile_multigrid(profile_func, profile_center, profile_intensity, profile_params, nu_start, nu_steps,                    grids,      radia, DEBUG=True):
    """
    Calculate FULL RANGE, i.e. the main line interval [profile_center-D,profile_center+D], where
       D=radia[-1]  - outer bound of the most coarse grid area.

    ATTENTION: the cutoff value is now included in the very last radius value.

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

    ngrids = len(grids)
    
    # Calculate nu_end from the most coarse grid. 
    # The reason of using coarsest grid is to avoid error accumulating.
    number_of_sections = len(grids[-1])
    nu_end = nu_start + 2*nu_steps[-1]*number_of_sections

    # Initialize line profile calls counter
    count = 0

    # Get index of the section of the finest grid containing line center
    section_idx_center = get_section_index_right(nu_start,nu_steps[0],value=profile_center)

    ###################################################################
    # Loop through ranges of the left side, starting from the center. #
    # Stop if the current range is lower than nu_start of the grid. ###
    ###################################################################
    if profile_center>nu_start:
        
        # initialize running variables
        radius_prev = 0
        upper_bound_idx = section_idx_center

        # do a for loop towards left, starting from profile center
        for igrid in range(ngrids):

            last_iteration = igrid==ngrids-1

            radius,nu_step,grid = radia[igrid],nu_steps[igrid],grids[igrid]

            # use coarser nu_step for section alignment between grid levels
            nu_step_coarser = nu_steps[igrid+1] if not last_iteration else nu_step

            number_of_sections = len(grid)

            if DEBUG: print('DEBUG: calc_center/left: -----------GRID', igrid, '-----------')
            if DEBUG: print('DEBUG: calc_center/left: last_iteration:',last_iteration)
            if DEBUG: print('DEBUG: calc_center/left: radius:',radius)
            if DEBUG: print('DEBUG: calc_center/left: radius_prev:',radius_prev)
            if DEBUG: print('DEBUG: calc_center/left: nu_step:',nu_step)
            if DEBUG: print('DEBUG: calc_center/left: nu_step_coarser:',nu_step_coarser)
            if DEBUG: print('DEBUG: calc_center/left: number_of_sections:',number_of_sections)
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
        
            lower_bound_idx_coarser = get_section_index_left(nu_start,nu_step_coarser,value=left_bound)
            lower_bound_idx = lower_bound_idx_coarser*2 if not last_iteration else lower_bound_idx_coarser
            if DEBUG: print('DEBUG: calc_center/left: lower_bound_idx_coarser:',lower_bound_idx_coarser)    
            if DEBUG: print('DEBUG: calc_center/left: lower_bound_idx:',lower_bound_idx)
            if DEBUG: print('DEBUG: calc_center/left: upper_bound_idx:',upper_bound_idx)
        
            # calculate profile on the selected part of the grid
            ncalc = accumulate_grid(profile_func,profile_center,profile_intensity,profile_params,lower_bound_idx,upper_bound_idx,nu_start,nu_step,grid,DEBUG)    
            count += ncalc

            if DEBUG: print('DEBUG: calc_center/left: ncalc:',ncalc)

            # aligned section index on coarser grid for the next iteration
            upper_bound_idx = lower_bound_idx_coarser

            radius_prev = radius

    ####################################################################
    # Loop through ranges of the right side, starting from the center. #
    # Stop if the current range is higher than nu_end of the grid. #####
    ####################################################################
    if profile_center<=nu_end:
        
        # initialize running variables
        radius_prev = 0
        lower_bound_idx = section_idx_center

        # do a for loop towards right, starting from profile center
        for igrid in range(ngrids):

            last_iteration = igrid==ngrids-1

            radius,nu_step,grid = radia[igrid],nu_steps[igrid],grids[igrid]

            # use coarser nu_step for section alignment between grid levels
            nu_step_coarser = nu_steps[igrid+1] if not last_iteration else nu_step

            number_of_sections = len(grid)

            if DEBUG: print('DEBUG: calc_center/right: -----------GRID', igrid, '-----------')
            if DEBUG: print('DEBUG: calc_center/right: last_iteration:',last_iteration)
            if DEBUG: print('DEBUG: calc_center/right: radius:',radius)
            if DEBUG: print('DEBUG: calc_center/right: radius_prev:',radius_prev)
            if DEBUG: print('DEBUG: calc_center/right: nu_step:',nu_step)
            if DEBUG: print('DEBUG: calc_center/right: nu_step_coarser:',nu_step_coarser)
            if DEBUG: print('DEBUG: calc_center/right: number_of_sections:',number_of_sections)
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

            if DEBUG: print('DEBUG: calc_center/right: lower_bound_idx:',lower_bound_idx)

            upper_bound_idx_coarser = get_section_index_right(nu_start,nu_step_coarser,value=right_bound)
            upper_bound_idx = upper_bound_idx_coarser*2 if not last_iteration else upper_bound_idx_coarser
            if DEBUG: print('DEBUG: calc_center/right: upper_bound_idx_coarser:',upper_bound_idx_coarser)  
            if DEBUG: print('DEBUG: calc_center/right: upper_bound_idx:',upper_bound_idx)
            
            # calculate profile on the selected part of the grid
            ncalc = accumulate_grid(profile_func,profile_center,profile_intensity,profile_params,lower_bound_idx,upper_bound_idx,nu_start,nu_step,grid,DEBUG)    
            count += ncalc

            if DEBUG: print('DEBUG: calc_center/right: ncalc:',ncalc)

            # aligned section index on coarser grid for the next iteration
            lower_bound_idx = upper_bound_idx_coarser

            radius_prev = radius

    return count

@njit(   uint32            (PROFILE_FUNC,      CALC_PARAMS_FUNC,   FLOAT64_1D,          FLOAT64_1D,   FLOAT64_2D,          INT32_1D,         UINT32_1D,          UINT32_1D,          INT32_2D,           FLOAT64_1D,         FLOAT64_1D,         float64,    float64,    float64,    float64, FLOAT64_1D,   GRID_LIST, FLOAT64_1D, boolean,   boolean     ),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH, parallel=True
)
def calc_profiles_multigrid(profile_func,      calc_params,       profile_centers, profile_intensities,   db_paramss,       par_indexes,     molec_ids,          local_iso_ids,      pair_index,         partition_ratios_lut, doppler_factors_lut, temperature,   pressure,   P_self,     nu_start,   nu_steps,       grids,      radia, DEBUG=True, OUTPUT=True):
    """ calculate multiple profiles with per-line parameter evaluation inside the loop """
    nlines = len(profile_centers)
    count = 0
    for i in prange(nlines):
        if OUTPUT:
            print('calculating line', i + 1, '/', nlines, profile_centers[i], profile_intensities[i])
        profile_center, profile_intensity, profile_params = calc_params(
            temperature,
            pressure,
            profile_centers[i],
            profile_intensities[i],
            db_paramss[i, :],
            par_indexes,
            molec_ids[i],
            local_iso_ids[i],
            pair_index,
            partition_ratios_lut,
            doppler_factors_lut,
            P_self,
        )
        if profile_intensity <= 0.0:
            continue
        if profile_params[0] <= 0.0 and profile_params[1] <= 0.0:
            continue
        count += calc_profile_multigrid(
            profile_func,
            profile_center,
            profile_intensity,
            profile_params,
            nu_start,
            nu_steps,
            grids,
            radia,
            DEBUG,
        )
    return count

@njit(   void              (FLOAT64_2D, FLOAT64_2D, boolean    ),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def interpolation_step_3pnt(grid_coarse,     grid_fine,  DEBUG=True):
    """ 
    Perform interpolation step from coarser to finer grid using simple 3-point Lagrange interpolation.
    The result will be added to the finer grid.

    ATTENTION: coarse and fine grid must satisfy the following condition:
       len(grid_fine) = 2*len(grid_coarse)-1
    """    
    nsections_coarse = len(grid_coarse)
    #nsections_fine = len(grid_fine)

    # check if the grid conditions are met
    #assert ngrid_fine == 2*ngrid_coarse-1, 'grid mismatch'

    if DEBUG: print('DEBUG: interpolation_step_3pnt: nsections_coarse:',nsections_coarse)
    #if DEBUG: print('DEBUG: interpolation_step_3pnt: nsections_fine:',nsections_fine)

    # loop through coarse grid, section by section
    for i in range(nsections_coarse):

        # get values of current section
        coarse_val_i = grid_coarse[i][0]
        coarse_val_ip1 = grid_coarse[i][1]
        coarse_val_ip2 = grid_coarse[i][2]

        # get index of section in the fine grid
        m = i*2

        # add coarse grid's continuus contribution to two sections of the fine grid for ...

        # ... left section, left point
        grid_fine[m][0] += coarse_val_i
        
        # ... left section, center point
        grid_fine[m][1] += 0.375*coarse_val_i + 0.75*coarse_val_ip1 - 0.125*coarse_val_ip2
        
        # ... left section, right point
        grid_fine[m][2] += coarse_val_ip1

        # ... right section, left point
        grid_fine[m+1][0] += coarse_val_ip1
        
        # ... right section, center point
        grid_fine[m+1][1] += -0.125*coarse_val_i + 0.75*coarse_val_ip1 + 0.375*coarse_val_ip2
        
        # ... right section, right point
        grid_fine[m+1][2] += coarse_val_ip2

    if DEBUG: print('DEBUG: interpolation_step_3pnt: m final:',m)

@njit(   void          (GRID_LIST, boolean    ),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def interpolation_chain(grids,        DEBUG=True):
    """ 
    Perform chain interpolation using simple 3-point Lagrange method.
    The overall result will be added to the finest grid.
    """
    for i in range(len(grids)-1,0,-1):
        grid_coarse = grids[i]
        grid_fine = grids[i-1]
        interpolation_step_3pnt(grid_coarse,grid_fine,DEBUG)

###########################
# GRID MANIPULATION UTILS #
###########################

@njit(   void  (GRID_LIST),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def clear_grids(grids):
    """ clear grids for the next usage """
    for grid in grids:
        grid[:] = 0.0

@njit(   GRID_LIST  (GRID_LIST),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def nanify_grids(grids):
    """ set the zero values to NaN: useful when plotting grids """
    out = List()
    for grid in grids:
        nrows = grid.shape[0]
        ncols = grid.shape[1]
        new_grid = np.empty((nrows, ncols), dtype=np.float64)
        for i in range(nrows):
            for j in range(ncols):
                val = grid[i, j]
                if val == 0.0:
                    new_grid[i, j] = np.nan
                else:
                    new_grid[i, j] = val
        out.append(new_grid)
    return out

@njit(   Tuple((FLOAT64_1D, FLOAT64_1D))  (float64, float64, FLOAT64_2D, boolean),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def collapse_grid(nu_start,nu_step,grid,final=False):
    """
    Collapse the 2d grid array of sections into 1d arrays.

    When final=False (default), keep all three points per section, including
    boundary points that may differ between neighbouring sections (for plotting
    intermediate grids).

    When final=True, omit the last point of each section because on the finest
    grid it duplicates the first point of the next section, yielding a strictly
    increasing wavenumber sequence.
    """
    number_of_sections = len(grid)
    npts = number_of_sections * 2 if final else number_of_sections * 3
    wns = np.empty(npts, dtype=np.float64)
    vals = np.empty(npts, dtype=np.float64)
    section_step = 2*nu_step
    nu = nu_start
    k = 0
    for i in range(number_of_sections):
        wns[k] = nu
        vals[k] = grid[i, 0]
        k += 1
        wns[k] = nu + nu_step
        vals[k] = grid[i, 1]
        k += 1
        if not final:
            wns[k] = nu + section_step
            vals[k] = grid[i, 2]
            k += 1
        nu += section_step
    return wns, vals

@njit(   uint32  (float64, float64),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def get_number_of_sections(nu_delta,nu_step):
    """
    Get number of sections of the grid from initial grid parameters.
    """
    nsects_float = nu_delta/(2*nu_step)
    number_of_sections = int(np.ceil(nsects_float))
    # check that nu_step evenly divides the range
    assert number_of_sections == nsects_float, 'step does not divide the given interval evenly'
    return number_of_sections

@njit(   FLOAT64_2D  (uint32),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def create_grid(number_of_sections):
    """
    Create "expanded" grid as a 2d array of sections.
    See the scheme of such grid in the accumulate_grid docstring.
    """
    return np.zeros((number_of_sections,3))

@njit(   Tuple((GRID_LIST, FLOAT64_1D))  (uint32, float64, uint32),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def create_multigrid_1(ngrids,nu_delta,nsect_coarse):
    """
    Create the system of grids, where each finer grid has the step twice less.
    Starting with number of sections given in nsect_coarse for the coarsest grid.
    """
    grids = List()
    nu_steps = np.empty(ngrids, dtype=np.float64)
    number_of_sections = nsect_coarse
    for i in range(ngrids): # loop starting from coarsest
        nu_step = nu_delta/number_of_sections/2
        grid = create_grid(number_of_sections)
        grids.insert(0, grid)
        nu_steps[ngrids-1-i] = nu_step
        number_of_sections *= 2
    return grids, nu_steps

@njit(   Tuple((GRID_LIST, FLOAT64_1D))  (uint32, float64, float64),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def create_multigrid_2(ngrids,nu_delta,nu_step_finest):
    """
    Create the system of grids, starting from the finest step.
    """
    grids = List()
    nu_steps = np.empty(ngrids, dtype=np.float64)
    nu_step = nu_step_finest
    for i in range(ngrids): # loop starting from finest
        section_step = nu_step*2
        number_of_sections = int(nu_delta/section_step)
        grid = create_grid(number_of_sections)
        nu_steps[i] = nu_step
        grids.append(grid)
        nu_step *= 2
    return grids, nu_steps

def derive_multigrid_layout(nu_range, resolution_coarse, resolution_target):
    """
    Derive legacy multigrid layout parameters from resolution-based inputs.

    resolution = section size = 2 * grid step
    """
    nsect_coarse = int(np.ceil(nu_range / resolution_coarse))
    nu_delta = nsect_coarse * resolution_coarse
    ngrids = int(np.log2(resolution_coarse / resolution_target)) + 2
    return nu_delta, nsect_coarse, ngrids

def create_multigrid_3(nu_range, resolution_coarse, resolution_target):
    """
    Create multigrid from spectral range and target resolutions.

    Inputs:
       nu_range - total spectral range in cm-1
       resolution_coarse - section size on the coarsest grid in cm-1
       resolution_target - desired finest section size in cm-1 (actual finest
           section size is the first one below this target)

    Returns:
       grids, nu_steps, nu_delta, nsect_coarse, ngrids
    """
    nu_delta, nsect_coarse, ngrids = derive_multigrid_layout(
        nu_range, resolution_coarse, resolution_target
    )
    grids, nu_steps = create_multigrid_1(ngrids, nu_delta, nsect_coarse)
    return grids, nu_steps, nu_delta, nsect_coarse, ngrids

@njit(   uint32  (float64, uint32, float64),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def fit_number_of_grids(nu_delta,nsect_coarse,nu_step_thresh):
    """
    Get minimal number of grids to give the finest nu_step that is less than 
    the "nu_step_thresh" target parameter.
    The input parameter nu_delta=nu_start-nu_end and nsect_coarse are fixed.
    """
    ngrids = int( np.ceil( np.log2(nu_delta/(nsect_coarse*nu_step_thresh))-1 ) ) + 1
    
    return ngrids

def print_multigrid_statistics(grids,nu_steps):
    """
    For each grid in the multigrid system, print its step, section step, 
    step size, and number of sections.
    """
    print('===================')
    print('= MULTIGRID STATS =')
    print('===================')
    i = 0
    for grid,nu_step in zip(grids,nu_steps):
        number_of_sections = grid.shape[0]
        #section_step = nu_delta/number_of_sections
        #nu_step = section_step/2
        section_step = nu_step*2
        print('grid index:',i)
        print('number of sections:',number_of_sections)
        print('section step:',section_step)
        print('grid step:',nu_step)
        print('===================')
        i += 1
