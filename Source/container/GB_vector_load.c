//------------------------------------------------------------------------------
// GB_vector_load: load C array into a dense GrB_Vector
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "GB_container.h"

void GB_vector_load
(
    // input/output:
    GrB_Vector V,           // vector to load from the C array X
    void **X,               // numerical array to load into V
    // input:
    GrB_Type type,          // type of X
    uint64_t n,             // # of entries in X
    uint64_t X_mem,         // memsize of X in bytes (>= n*(sizeof the type))
                            // and arena
    bool readonly           // if true, X is treated as readonly
)
{

    //--------------------------------------------------------------------------
    // clear prior content of V and load X, making V a dense GrB_Vector
    //--------------------------------------------------------------------------

    // V->user_name is preserved; all other content is freed.  get/set controls
    // (hyper_switch, bitmap_switch, [pji]_control, etc) are preserved, except
    // that V->sparsity_control is revised to allow V to become a full vector.

    GB_phybix_free ((GrB_Matrix) V) ;

    V->type = type ;
    V->plen = -1 ;
    V->vlen = n ;
    V->vdim = 1 ;
    V->nvec = 1 ;
    GB_nvec_nonempty_set ((GrB_Matrix) V, (n == 0) ? 0 : 1) ;
    V->nvals = n ;
    V->sparsity_control = V->sparsity_control | GxB_FULL ;
    V->is_csc = true ;
    V->jumbled = false ;
    V->iso = false ;
    V->p_is_32 = false ;
    V->j_is_32 = false ;
    V->i_is_32 = false ;

    //--------------------------------------------------------------------------
    // load the content into V
    //--------------------------------------------------------------------------

    V->x = (*X) ;
    V->x_shallow = (V->x == NULL) ? false : readonly ;
    V->x_mem = X_mem ;      // memsize and data_arena
    if (!readonly)
    { 
        // tell the caller that X has been moved into V
        (*X) = NULL ;
    }

    // V is now a valid GrB_Vector of length n, in the full format
    V->magic = GB_MAGIC ;
}

//------------------------------------------------------------------------------
// GB_vector_load_from: load an array of a matrix into a dense GrB_Vector
//------------------------------------------------------------------------------

void GB_vector_load_from
(
    // input/output:
    GrB_Vector V,           // vector to load
    GrB_Matrix A,           // matrix that gives up one of its arrays
    // input:
    int which,              // a single array of A, not GB_COW_PTR_Y
    GrB_Type type,          // type of the array
    uint64_t n              // # of entries in the array
)
{
    // load nothing, so that V gets its type, length, and format, and then
    // move the array of A into V->x (its mem state, read-only flag, and
    // reference counter move with it)
    void *nothing = NULL ;
    GB_vector_load (V, &nothing, type, n, 0, false) ;
    GB_cow_steal_to ((GrB_Matrix) V, GB_COW_PTR_X, A, which) ;
}
