//------------------------------------------------------------------------------
// GB_hyper_shallow: create a sparse version of a hypersparse matrix
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// On input C must exist, as a header from GB_matrix_header_new with no
// content.  C is constructed as a sparse version of the hypersparse matrix A,
// with one vector for each vector in the hyperlist of A.  C shares A->p,
// A->i, and A->x (see GB_cow_view); no other memory is allocated, except
// for the reference counters of those arrays, the first time they are shared.
// If A is iso then so is C.

#include "GB.h"
#include "convert/GB_convert.h"

GrB_Info GB_hyper_shallow           // construct C
(
    GrB_Matrix C,                   // output sparse matrix, existing header
    const GrB_Matrix A              // input hypersparse matrix, not modified.
)
{ 

    //--------------------------------------------------------------------------
    // check inputs
    //--------------------------------------------------------------------------

    ASSERT_MATRIX_OK (A, "hyper_shallow input", GB0) ;
    ASSERT (C != NULL && C->magic == GB_MAGIC2) ;
    ASSERT (GB_IS_HYPERSPARSE (A)) ;
    ASSERT (!GB_PENDING (A)) ;

    //--------------------------------------------------------------------------
    // construct the hyper_shallow version
    //--------------------------------------------------------------------------

    // C has no hyperlist, and its dimension reduces to the # of vectors in A
    int64_t anvec = A->nvec ;
    GrB_Info info = GB_new (&C, // sparse, existing header
        A->type, A->vlen, anvec, GB_ph_null, A->is_csc, GxB_SPARSE,
        A->hyper_switch, 0, A->p_is_32, A->j_is_32, A->i_is_32,
        GB_arena (C->header_mem), C->data_arena) ;
    ASSERT (info == GrB_SUCCESS) ;

    // C shares A->p, A->i, and A->x, with the scalars that describe them
    info = GB_cow_view (C, A, GB_COW_PTR_P | GB_COW_PTR_I | GB_COW_PTR_X) ;
    if (info != GrB_SUCCESS)
    { 
        // out of memory; C has no content
        return (info) ;
    }

    C->plen = anvec ;
    C->nvec = anvec ;
    GB_nvec_nonempty_set (C, anvec) ;
    C->nvals = A->nvals ;
    C->sparsity_control = A->sparsity_control ;
    C->bitmap_switch = A->bitmap_switch ;
    C->magic = GB_MAGIC ;

    //--------------------------------------------------------------------------
    // return result
    //--------------------------------------------------------------------------

    ASSERT_MATRIX_OK (C, "hyper_shallow output", GB0) ;
    ASSERT (GB_IS_SPARSE (C)) ;
    return (GrB_SUCCESS) ;
}

