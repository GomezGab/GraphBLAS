//------------------------------------------------------------------------------
// GB_export: export a matrix or vector (HISTORICAL)
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// No conversion is done, except: the matrix A is moved to the data arena
// determined by the Context or global context if no Context is engaged (if not
// already there), A is convert to non-iso if requested, and all integers are
// converted to 64-bits.  The matrix is exported in its current sparsity
// structure and by-row/by-col format.

// If unpacking is true, the header arena of A remains unchanged.
// Otherwise, A is freed so it is no longer in any arena.

// All uses of this method are historical.

#include "import_export/GB_export.h"

#define GB_FREE_ALL                         \
{                                           \
    GB_Matrix_free (&T) ;                   \
}

//------------------------------------------------------------------------------
// GB_export_array: hand one array of A to the user application
//------------------------------------------------------------------------------

// A must hold the array alone (see GB_cow_own in GB_export), so this cannot
// fail and does not copy anything.

static void GB_export_array
(
    GrB_Matrix A,
    int which,
    void **X,
    uint64_t *X_memsize
)
{ 
    uint64_t X_mem ;
    bool readonly ;
    #ifdef GB_DEBUG
    GrB_Info info =
    #endif
    GB_cow_unload (A, which, X, &X_mem, &readonly) ;
    ASSERT (info == GrB_SUCCESS && !readonly) ;
    GBMDUMP ("export from memtable: %p\n", *X) ;
    GB_Global_memtable_remove (*X) ;
    (*X_memsize) = GB_memsize (X_mem) ;
}

//------------------------------------------------------------------------------
// GB_export
//------------------------------------------------------------------------------

GrB_Info GB_export      // export/unpack a matrix in any format
(
    bool unpacking,     // unpack if true, export and free if false.

    GrB_Matrix *A,      // handle of matrix to export and free, or unpack
    GrB_Type *type,     // type of matrix to export
    uint64_t *vlen,     // vector length
    uint64_t *vdim,     // vector dimension
    bool is_sparse_vector,      // true if A is a sparse GrB_Vector

    // the 5 arrays:
    uint64_t **Ap,      // pointers
    uint64_t *Ap_memsize,  // size of Ap in bytes

    uint64_t **Ah,      // vector indices
    uint64_t *Ah_memsize,  // size of Ah in bytes

    int8_t **Ab,        // bitmap
    uint64_t *Ab_memsize,  // size of Ab in bytes

    uint64_t **Ai,      // indices
    uint64_t *Ai_memsize,  // size of Ai in bytes

    void **Ax,          // values
    uint64_t *Ax_memsize,  // size of Ax in bytes

    // additional information for specific formats:
    uint64_t *nvals,    // # of entries for bitmap format.
    bool *jumbled,      // if true, sparse/hypersparse may be jumbled.
    uint64_t *nvec,     // size of Ah for hypersparse format.

    // information for all formats:
    int *sparsity,      // hypersparse, sparse, bitmap, or full
    bool *is_csc,       // if true then matrix is by-column, else by-row
    bool *iso,          // if true then A is iso and only one entry is returned
                        // in Ax, regardless of nvals(A).
    GB_Werk Werk
)
{

    //--------------------------------------------------------------------------
    // check inputs
    //--------------------------------------------------------------------------

    GrB_Info info ;

    int data_arena = GB_Context_data_arena ( ) ;
    uint64_t mem = GB_mem (data_arena, 0) ;

    GrB_Matrix T = NULL ;   // holds the A->p and A->h of an unpacked A
    ASSERT (A != NULL) ;
    GB_RETURN_IF_NULL (*A) ;

    //--------------------------------------------------------------------------
    // ensure the data_arena of A matches the Context data arena
    //--------------------------------------------------------------------------

    (*A)->data_arena = data_arena ;
    GB_OK (GB_wait_arenas (*A)) ;

    //--------------------------------------------------------------------------
    // ensure the matrix is all-64-bit
    //--------------------------------------------------------------------------

    GB_OK (GB_convert_int (*A, false, false, false, false)) ;

    //--------------------------------------------------------------------------
    // check more inputs
    //--------------------------------------------------------------------------

    GB_RETURN_IF_NULL_OR_INVALID (*A) ;
    ASSERT_MATRIX_OK (*A, "A to export", GB0) ;
    ASSERT (!GB_ZOMBIES (*A)) ;
    ASSERT (GB_JUMBLED_OK (*A)) ;
    ASSERT (!GB_PENDING (*A)) ;

    GB_RETURN_IF_NULL (type) ;
    GB_RETURN_IF_NULL (vlen) ;
    GB_RETURN_IF_NULL (vdim) ;
    GB_RETURN_IF_NULL (Ax) ;
    GB_RETURN_IF_NULL (Ax_memsize) ;

    int s = GB_sparsity (*A) ;

    switch (s)
    {
        case GxB_HYPERSPARSE : 
            GB_RETURN_IF_NULL (nvec) ;
            GB_RETURN_IF_NULL (Ah) ; GB_RETURN_IF_NULL (Ah_memsize) ;
            // fall through to the sparse case

        case GxB_SPARSE : 
            if (is_sparse_vector)
            { 
                GB_RETURN_IF_NULL (nvals) ;
            }
            else
            { 
                GB_RETURN_IF_NULL (Ap) ; GB_RETURN_IF_NULL (Ap_memsize) ;
            }
            GB_RETURN_IF_NULL (Ai) ; GB_RETURN_IF_NULL (Ai_memsize) ;
            break ;

        case GxB_BITMAP : 
            GB_RETURN_IF_NULL (nvals) ;
            GB_RETURN_IF_NULL (Ab) ; GB_RETURN_IF_NULL (Ab_memsize) ;
            // fall through to the full case

        case GxB_FULL : 
            break ;

        default: ;
    }

    //--------------------------------------------------------------------------
    // allocate the new A->p and A->h if unpacking
    //--------------------------------------------------------------------------

    // The unpacked A is empty: hypersparse with plen 1 and no vectors if
    // avdim > 1, and sparse otherwise.  Its new A->p and A->h are allocated
    // now, in the empty matrix T, each with its reference counter, so that
    // nothing can fail once an array has been handed to the user.

    int64_t avdim = (*A)->vdim ;
    if (unpacking)
    { 
        GB_OK (GB_new (&T, // new header
            (*A)->type, (*A)->vlen, avdim, GB_ph_calloc, (*A)->is_csc,
            (avdim > 1) ? GxB_HYPERSPARSE : GxB_SPARSE,
            GB_Global_hyper_switch_get ( ), 1, false, false, false,
            data_arena, data_arena)) ;
        ASSERT (T->plen == ((avdim == 0) ? 0 : 1)) ;
        ASSERT (T->nvec == ((avdim == 1) ? 1 : 0)) ;
    }

    //--------------------------------------------------------------------------
    // ensure A is non-iso if requested, or export A as-is
    //--------------------------------------------------------------------------

    if (iso == NULL)
    {
        // ensure A is non-iso
        if ((*A)->iso)
        { 
            GBURBLE ("(iso to non-iso export) ") ;
        }
        GB_OK (GB_convert_any_to_non_iso (*A, true)) ;
        ASSERT (!((*A)->iso)) ;
    }
    else
    {
        // do not convert the matrix; export A as-is, either iso or non-iso
        (*iso) = (*A)->iso ;
        if (*iso)
        { 
            GBURBLE ("(iso export) ") ;
        }
    }

    //--------------------------------------------------------------------------
    // export the matrix
    //--------------------------------------------------------------------------

    // The user application gets plain blocks that it can free, so A must
    // hold every array it exports alone.  An array shared with another
    // matrix is copied here, before anything is exported, so A is unchanged
    // if a copy cannot be made.
    GB_OK (GB_cow_own (*A, GB_COW_PTR_PHBIX, GB_Context_nthreads_max ( ))) ;

    (*type) = (*A)->type ;
    (*vlen) = (*A)->vlen ;
    (*vdim) = avdim ;

    // export A->x
    GB_export_array (*A, GB_COW_PTR_X, Ax, Ax_memsize) ;

    switch (s)
    {
        case GxB_HYPERSPARSE : 
            (*nvec) = (*A)->nvec ;

            // export A->h
            GB_export_array (*A, GB_COW_PTR_H, (void **) Ah, Ah_memsize) ;
            // fall through to the sparse case

        case GxB_SPARSE : 
            if (jumbled != NULL)
            { 
                (*jumbled) = (*A)->jumbled ;
            }

            // export A->p, unless A is a sparse vector in CSC format
            if (is_sparse_vector)
            { 
                uint64_t *restrict Ap = (*A)->p ;       // OK; 64-bit only
                (*nvals) = Ap [1] ;
            }
            else
            { 
                GB_export_array (*A, GB_COW_PTR_P, (void **) Ap, Ap_memsize) ;
            }

            // export A->i
            GB_export_array (*A, GB_COW_PTR_I, (void **) Ai, Ai_memsize) ;
            break ;

        case GxB_BITMAP : 
            (*nvals) = (*A)->nvals ;

            // export A->b
            GB_export_array (*A, GB_COW_PTR_B, (void **) Ab, Ab_memsize) ;

        case GxB_FULL : 

        default: ;
    }

    if (sparsity != NULL)
    { 
        (*sparsity) = s ;
    }
    if (is_csc != NULL)
    { 
        (*is_csc) = (*A)->is_csc ;
    }

    //--------------------------------------------------------------------------
    // free or clear the GrB_Matrix
    //--------------------------------------------------------------------------

    // both export and unpack free the hyper_hash, A->Y

    if (unpacking)
    { 
        // unpack: clear the matrix, leaving it hypersparse (or sparse if
        // it is a vector (vdim of 1) or has vdim of zero)
        GB_phybix_free (*A) ;
        GB_cow_steal (*A, T, GB_COW_PTR_P | GB_COW_PTR_H) ;
        (*A)->plen = T->plen ;
        (*A)->nvec = T->nvec ;
        (*A)->magic = GB_MAGIC ;
        (*A)->p_is_32 = false ;
        (*A)->j_is_32 = false ;
        (*A)->i_is_32 = false ;
        GB_Matrix_free (&T) ;
        ASSERT_MATRIX_OK (*A, "A unpacked", GB0) ;
    }
    else
    { 
        // GxB_export: free the header of A, and A->p if A is a sparse
        // GrB_Vector.
        GB_Matrix_free (A) ;
        ASSERT ((*A) == NULL) ;
    }

    #pragma omp flush
    return (GrB_SUCCESS) ;
}

