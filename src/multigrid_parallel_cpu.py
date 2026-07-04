from .multigrid import *

from numba import prange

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
