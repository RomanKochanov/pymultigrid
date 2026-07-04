from .multigrid import *

from numba import prange

GRID_LIST_LIST = ListType(GRID_LIST)

###################################
# MULTIGRID CALCULATION FUNCTIONS #
###################################

@njit(   GRID_LIST  (GRID_LIST),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def clone_grids(grids):
    """Create a zero-filled copy of a multigrid system."""
    out = List.empty_list(FLOAT64_2D)
    for igrid in range(len(grids)):
        grid = grids[igrid]
        nrows, ncols = grid.shape
        out.append(np.zeros((nrows, ncols), dtype=np.float64))
    return out

@njit(   GRID_LIST_LIST  (GRID_LIST, int64),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH
)
def create_thread_private_grids(grids, nthreads):
    """Allocate one private multigrid copy per worker thread."""
    out = List.empty_list(GRID_LIST)
    for _ in range(nthreads):
        out.append(clone_grids(grids))
    return out

@njit(   void  (GRID_LIST, GRID_LIST_LIST),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH, parallel=True
)
def reduce_thread_grids(target_grids, thread_grids):
    """Sum thread-private grid copies into the shared target grids."""
    nthreads = len(thread_grids)
    for igrid in prange(len(target_grids)):
        target = target_grids[igrid]
        for t in range(nthreads):
            target += thread_grids[t][igrid]

@njit(   uint32            (PROFILE_FUNC,      CALC_PARAMS_FUNC,   FLOAT64_1D,          FLOAT64_1D,   FLOAT64_2D,          INT32_1D,         UINT32_1D,          UINT32_1D,          INT32_2D,           FLOAT64_1D,         FLOAT64_1D,         float64,    float64,    float64,    float64, FLOAT64_1D,   GRID_LIST, FLOAT64_1D, boolean,   boolean     ),
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH, parallel=True
)
def calc_profiles_multigrid(profile_func,      calc_params,       profile_centers, profile_intensities,   db_paramss,       par_indexes,     molec_ids,          local_iso_ids,      pair_index,         partition_ratios_lut, doppler_factors_lut, temperature,   pressure,   P_self,     nu_start,   nu_steps,       grids,      radia, DEBUG=True, OUTPUT=True):
    """ calculate multiple profiles with per-line parameter evaluation inside the loop """
    nlines = len(profile_centers)
    nthreads = numba.get_num_threads()
    thread_grids = create_thread_private_grids(grids, nthreads)
    thread_counts = np.zeros(nthreads, dtype=np.uint32)

    for tid in prange(nthreads):
        i_start = tid * nlines // nthreads
        i_end = (tid + 1) * nlines // nthreads
        local_grids = thread_grids[tid]
        local_count = 0
        for i in range(i_start, i_end):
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
            local_count += calc_profile_multigrid(
                profile_func,
                profile_center,
                profile_intensity,
                profile_params,
                nu_start,
                nu_steps,
                local_grids,
                radia,
                DEBUG,
            )
        thread_counts[tid] = local_count

    reduce_thread_grids(grids, thread_grids)

    count = 0
    for t in range(nthreads):
        count += thread_counts[t]
    return count

@njit(   void              (FLOAT64_2D, FLOAT64_2D, boolean    ),  # DEBUG THIS FUNCTION, IT GIVES WRONG RESULTS WHEN PARALLEL=TRUE
         cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH, parallel=False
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
    for i in prange(nsections_coarse):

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

@njit(FLOAT64_1D(float64, float64, FLOAT64_1D, FLOAT64_2D),
      cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH, parallel=True
)
def final_interpolation_values(nu_start, nu_step, wn_out, grid): # DEBUG THIS BECAUSE THE PARALLEL=TRUE DOES NOT GIVE ANY SPEEDUP
    """
    Parallel version of final_interpolation_values: each output wavenumber is
    interpolated independently over the finest multigrid sections.
    """
    section_step = 2.0 * nu_step
    inv_nu_step = 1.0 / nu_step
    nsections = grid.shape[0]
    n_out = len(wn_out)
    vals = np.empty(n_out, dtype=np.float64)
    last_section = nsections - 1

    for k in prange(n_out):
        nu = wn_out[k]

        section_idx = int((nu - nu_start) / section_step)
        if section_idx < 0:
            section_idx = 0
        elif section_idx > last_section:
            section_idx = last_section

        nu_section_base = nu_start + section_idx * section_step
        t = (nu - nu_section_base) * inv_nu_step
        vals[k] = lagrange3(
            grid[section_idx, 0],
            grid[section_idx, 1],
            grid[section_idx, 2],
            t,
        )

    return vals
