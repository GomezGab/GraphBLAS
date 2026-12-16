//------------------------------------------------------------------------------
// GB_extractTuples_prep: prepare an output GrB_Vector for extractTuples
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// GB_extractTuples_prep ensures that an output GrB_Vector for I, J, or X is
// dense, of size nvals-by-1, and the right type.

#include "GB.h"
#include "extractTuples/GB_extractTuples.h"
#include "container/GB_container.h"

GrB_Info GB_extractTuples_prep
(
    GrB_Vector V,               // an output vector for I, J, or X
    uint64_t nvals,             // # of values V must hold
    const GrB_Type vtype        // desired type of V
)
{ 

    //--------------------------------------------------------------------------
    // check inputs
    //--------------------------------------------------------------------------

    if (V == NULL)
    { 
        // nothing to do; this component is not requested
        return (GrB_SUCCESS) ;
    }

    int data_arena = V->data_arena ;
    uint64_t mem = GB_mem (data_arena, 0) ;

    //--------------------------------------------------------------------------
    // quick return if V already has the right properties
    //--------------------------------------------------------------------------

    uint64_t required_memsize = nvals * vtype->size ;
    // V->x is overwritten by the caller, so it must not be shallow or shared
    if (GB_IS_FULL (V) && V->nvals == nvals && V->vlen == nvals &&
        V->type == vtype && !(V->x_shallow) &&
        !GB_cow_is_shared ((GrB_Matrix) V, GB_COW_PTR_X) &&
        GB_memsize (V->x_mem) >= required_memsize)
    { 
        // nothing to do; the vector is already in the right format
        return (GrB_SUCCESS) ;
    }

    //--------------------------------------------------------------------------
    // remove V->x and free all other content
    //--------------------------------------------------------------------------

    // V->x is reused (and overwritten) only if V holds it alone: it is not
    // reused if it is read-only, or shared with another matrix
    void *Vx = NULL ;
    uint64_t Vx_mem = mem ;
    if (!V->x_shallow && !GB_cow_is_shared ((GrB_Matrix) V, GB_COW_PTR_X))
    { 
        // this cannot fail, since V->x is not shared
        bool readonly ;
        #ifdef GB_DEBUG
        GrB_Info info =
        #endif
        GB_cow_unload ((GrB_Matrix) V, GB_COW_PTR_X, &Vx, &Vx_mem, &readonly) ;
        ASSERT (info == GrB_SUCCESS && !readonly) ;
    }
    // The rest of V is freed when Vx is loaded back below.  V keeps the
    // counter of V->x as a spare for that load, so it does not allocate one.

    //--------------------------------------------------------------------------
    // ensure Vx is large enough
    //--------------------------------------------------------------------------

    if (required_memsize > GB_memsize (Vx_mem))
    { 
        // If Vx is not large enough, reallocate it.  If Vx was initially not
        // empty, it means the space is growing incrementally, so add 25% extra
        // space for future growth.
        GB_FREE_MEMORY (&Vx, Vx_mem) ;
        int64_t n = nvals + ((GB_memsize (Vx_mem) == 0) ? 0 : (nvals / 4)) ;
        Vx = GB_MALLOC_MEMORY (n, vtype->size, &Vx_mem) ;
        if (Vx == NULL)
        { 
            // V may have lost V->x above, so it must not look valid
            GB_phybix_free ((GrB_Matrix) V) ;
            return (GrB_OUT_OF_MEMORY) ;
        }
    }

    //--------------------------------------------------------------------------
    // load Vx back, to create V as a dense nvals-by-1 vector of type vtype
    //--------------------------------------------------------------------------

    GrB_Info info = GB_vector_load (V, &Vx, vtype, nvals, Vx_mem, false) ;
    if (info != GrB_SUCCESS)
    { 
        // out of memory
        GB_FREE_MEMORY (&Vx, Vx_mem) ;
        return (info) ;
    }
    ASSERT_VECTOR_OK (V, "V prepped", GB0) ;
    return (GrB_SUCCESS) ;
}

