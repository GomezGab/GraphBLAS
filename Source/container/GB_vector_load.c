//------------------------------------------------------------------------------
// GB_vector_load: load C array into a dense GrB_Vector
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "GB_container.h"
#include "pending/GB_Pending.h"

GrB_Info GB_vector_load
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
    // V->x becomes X
    //--------------------------------------------------------------------------

    // V adopts X before anything else in V changes, so that V and (*X) are
    // unchanged if out of memory.  The reference counter that V->x gives up
    // is reused if it is in the arena of X: the spare kept by an unload of V
    // (GB_cow_unload), or the counter of a block that V->x held alone.  An
    // unload followed by a load in the same arena thus neither allocates nor
    // frees anything.  A read-only X gets no counter, and cannot fail.

    if (readonly && (*X) != NULL)
    { 
        GB_cow_adopt_readonly ((GrB_Matrix) V, GB_COW_PTR_X, *X, X_mem) ;
    }
    else
    { 
        // (*X) is set to NULL, to tell the caller that X has been moved into V
        GrB_Info info = GB_cow_adopt ((GrB_Matrix) V, GB_COW_PTR_X, X, X_mem) ;
        if (info != GrB_SUCCESS)
        { 
            // out of memory: V and (*X) are unchanged
            return (info) ;
        }
    }

    //--------------------------------------------------------------------------
    // clear the rest of V, making V a dense GrB_Vector
    //--------------------------------------------------------------------------

    // V->user_name is preserved; all other content is freed.  get/set controls
    // (hyper_switch, bitmap_switch, [pji]_control, etc) are preserved, except
    // that V->sparsity_control is revised to allow V to become a full vector.

    GB_phy_free ((GrB_Matrix) V) ;
    GB_cow_drop ((GrB_Matrix) V, GB_COW_PTR_B | GB_COW_PTR_I) ;
    GB_Pending_free (&(V->Pending)) ;
    GB_FREE_MEMORY (&(V->logger), V->logger_mem) ;
    V->nzombies = 0 ;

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

    // V is now a valid GrB_Vector of length n, in the full format
    V->magic = GB_MAGIC ;
    return (GrB_SUCCESS) ;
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
    #ifdef GB_DEBUG
    GrB_Info info =
    #endif
    GB_vector_load (V, &nothing, type, n, 0, false) ;
    ASSERT (info == GrB_SUCCESS) ;      // a NULL block cannot fail
    GB_cow_steal_to ((GrB_Matrix) V, GB_COW_PTR_X, A, which) ;
}
