//------------------------------------------------------------------------------
// GB_mex_test85: unpack and pack a hypersparse matrix and its hyper_hash
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// This test follows the example in GxB_unpack_HyperHash: unpack the hyper_hash
// Y of A, unpack the rest of A, pack it back into A, and then pack Y into A.
// The data is not changed.  All integers of A are 64-bit when A is packed, but
// Y has 32-bit integers if A had 32-bit integers before it was unpacked.

// This triggers a bug in v10.5.3, fixed in v10.6.0.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&A) ;              \
    GrB_Matrix_free (&Y) ;              \
}

#define N 10000
#define NVEC 100

//------------------------------------------------------------------------------
// check_matrix: check A, which has the entries A (97*k, 89*k) = k+1
//------------------------------------------------------------------------------

static void check_matrix
(
    GrB_Matrix A
)
{
    GrB_Info info ;
    GrB_Index nvals ;
    OK (GxB_Matrix_fprint (A, "A", GxB_SILENT, NULL)) ;
    OK (GrB_Matrix_nvals (&nvals, A)) ;
    CHECK (nvals == NVEC) ;
    for (int64_t k = 0 ; k < NVEC ; k++)
    {
        int64_t x = -1 ;
        OK (GrB_Matrix_extractElement_INT64 (&x, A, 97*k, 89*k)) ;
        CHECK (x == k+1) ;
    }
}

//------------------------------------------------------------------------------
// GB_mex_test85 mexFunction
//------------------------------------------------------------------------------

void mexFunction
(
    int nargout,
    mxArray *pargout [ ],
    int nargin,
    const mxArray *pargin [ ]
)
{

    //--------------------------------------------------------------------------
    // startup GraphBLAS
    //--------------------------------------------------------------------------

    GrB_Info info ;
    bool malloc_debug = GB_mx_get_global (true) ;
    GrB_Matrix A = NULL, Y = NULL ;

    //--------------------------------------------------------------------------
    // test A by row and by column, with 32-bit and 64-bit integers
    //--------------------------------------------------------------------------

    for (int by_col = 0 ; by_col <= 1 ; by_col++)
    {
        for (int bits = 32 ; bits <= 64 ; bits += 32)
        {

            //------------------------------------------------------------------
            // create A, hypersparse with a hyper_hash
            //------------------------------------------------------------------

            int rbits, cbits ;
            OK (GrB_Matrix_new (&A, GrB_INT64, N, N)) ;
            OK (GrB_set (A, by_col ? GrB_COLMAJOR : GrB_ROWMAJOR,
                GrB_STORAGE_ORIENTATION_HINT)) ;
            OK (GrB_set (A, GxB_HYPERSPARSE, GxB_SPARSITY_CONTROL)) ;
            OK (GrB_set (A, bits, GxB_ROWINDEX_INTEGER_HINT)) ;
            OK (GrB_set (A, bits, GxB_COLINDEX_INTEGER_HINT)) ;
            for (int64_t k = 0 ; k < NVEC ; k++)
            {
                OK (GrB_Matrix_setElement_INT64 (A, k+1, 97*k, 89*k)) ;
            }
            OK (GrB_Matrix_wait (A, GrB_MATERIALIZE)) ;
            check_matrix (A) ;
            CHECK (GB_IS_HYPERSPARSE (A)) ;
            CHECK (A->Y != NULL) ;
            OK (GrB_get (A, &rbits, GxB_ROWINDEX_INTEGER_BITS)) ;
            OK (GrB_get (A, &cbits, GxB_COLINDEX_INTEGER_BITS)) ;
            CHECK (rbits == bits && cbits == bits) ;

            //------------------------------------------------------------------
            // unpack all of A, and pack it back into A
            //------------------------------------------------------------------

            GrB_Index *Ap = NULL, *Ah = NULL, *Ai = NULL ;
            void *Ax = NULL ;
            uint64_t Ap_memsize, Ah_memsize, Ai_memsize, Ax_memsize, nvec ;
            bool iso, jumbled ;

            OK (GxB_unpack_HyperHash (A, &Y, NULL)) ;
            CHECK (Y != NULL) ;
            CHECK (A->Y == NULL) ;

            if (by_col)
            {
                OK (GxB_Matrix_unpack_HyperCSC (A, &Ap, &Ah, &Ai, &Ax,
                    &Ap_memsize, &Ah_memsize, &Ai_memsize, &Ax_memsize,
                    &iso, &nvec, &jumbled, NULL)) ;
                OK (GxB_Matrix_pack_HyperCSC (A, &Ap, &Ah, &Ai, &Ax,
                    Ap_memsize, Ah_memsize, Ai_memsize, Ax_memsize,
                    iso, nvec, jumbled, NULL)) ;
            }
            else
            {
                OK (GxB_Matrix_unpack_HyperCSR (A, &Ap, &Ah, &Ai, &Ax,
                    &Ap_memsize, &Ah_memsize, &Ai_memsize, &Ax_memsize,
                    &iso, &nvec, &jumbled, NULL)) ;
                OK (GxB_Matrix_pack_HyperCSR (A, &Ap, &Ah, &Ai, &Ax,
                    Ap_memsize, Ah_memsize, Ai_memsize, Ax_memsize,
                    iso, nvec, jumbled, NULL)) ;
            }

            // Y is moved into A
            OK (GxB_pack_HyperHash (A, &Y, NULL)) ;
            CHECK (Y == NULL) ;
            CHECK (A->Y != NULL) ;

            //------------------------------------------------------------------
            // check the result
            //------------------------------------------------------------------

            check_matrix (A) ;
            GrB_Matrix_free (&A) ;
        }
    }

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test85:  all tests passed\n\n") ;
}

