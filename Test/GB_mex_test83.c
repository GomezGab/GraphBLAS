//------------------------------------------------------------------------------
// GB_mex_test83: test C = f(A) when C and A have different integer sizes
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// If A is hypersparse with a hyper_hash A->Y, then the result of C = f(A) can
// start as a shallow copy of A, including A->Y.  The integers in the result
// are then converted to the sizes requested by C, and C->Y must match them.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&A) ;              \
    GrB_Matrix_free (&C) ;              \
}

// A and C are N-by-N, with NVEC entries, each in its own vector
#define N 10000
#define NVEC 100

//------------------------------------------------------------------------------
// check_result: check all entries of C, where C(97*k,7*k) = s*(k+1)
//------------------------------------------------------------------------------

static void check_result
(
    GrB_Matrix C,
    int64_t s
)
{
    GrB_Info info ;
    GrB_Index nvals ;
    int64_t x ;
    OK (GxB_Matrix_fprint (C, "C", GxB_SILENT, NULL)) ;
    OK (GrB_Matrix_nvals (&nvals, C)) ;
    CHECK (nvals == NVEC) ;
    for (int k = 0 ; k < NVEC ; k++)
    {
        x = 0 ;
        OK (GrB_Matrix_extractElement_INT64 (&x, C, 97*k, 7*k)) ;
        CHECK (x == s * (k+1)) ;
        // this entry is not present
        info = GrB_Matrix_extractElement_INT64 (&x, C, 97*k+1, 7*k+1) ;
        CHECK (info == GrB_NO_VALUE) ;
    }
}

//------------------------------------------------------------------------------
// GB_mex_test83 mexFunction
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
    GrB_Matrix A = NULL, C = NULL ;
    int bits ;

    //--------------------------------------------------------------------------
    // C = f(A) for all combinations of 32-bit and 64-bit integers
    //--------------------------------------------------------------------------

    // bit 0: A and C are held by column, not by row
    // bit 1: A has 64-bit row and column indices, not 32-bit
    // bit 2: C has 64-bit row and column indices, not 32-bit
    for (int trial = 0 ; trial < 8 ; trial++)
    {
        int orientation = (trial & 1) ? GrB_COLMAJOR : GrB_ROWMAJOR ;
        int abits = (trial & 2) ? 64 : 32 ;
        int cbits = (trial & 4) ? 64 : 32 ;

        for (int op = 0 ; op <= 4 ; op++)
        {

            //------------------------------------------------------------------
            // create A, with a hyper_hash
            //------------------------------------------------------------------

            OK (GrB_Matrix_new (&A, GrB_INT64, N, N)) ;
            OK (GrB_set (A, orientation, GrB_STORAGE_ORIENTATION_HINT)) ;
            OK (GrB_set (A, abits, GxB_ROWINDEX_INTEGER_HINT)) ;
            OK (GrB_set (A, abits, GxB_COLINDEX_INTEGER_HINT)) ;
            for (int k = 0 ; k < NVEC ; k++)
            {
                OK (GrB_Matrix_setElement_INT64 (A, k+1, 97*k, 7*k)) ;
            }
            OK (GrB_wait (A, GrB_MATERIALIZE)) ;
            OK (GrB_get (A, &bits, GxB_ROWINDEX_INTEGER_BITS)) ;
            CHECK (bits == abits) ;
            OK (GrB_get (A, &bits, GxB_COLINDEX_INTEGER_BITS)) ;
            CHECK (bits == abits) ;
            CHECK (GB_IS_HYPERSPARSE (A)) ;
            CHECK (A->Y != NULL) ;

            //------------------------------------------------------------------
            // create C, and compute C = f(A)
            //------------------------------------------------------------------

            OK (GrB_Matrix_new (&C, GrB_INT64, N, N)) ;
            OK (GrB_set (C, orientation, GrB_STORAGE_ORIENTATION_HINT)) ;
            OK (GrB_set (C, cbits, GxB_ROWINDEX_INTEGER_HINT)) ;
            OK (GrB_set (C, cbits, GxB_COLINDEX_INTEGER_HINT)) ;

            int64_t s = 1 ;
            switch (op)
            {
                case 0 :
                    OK (GrB_Matrix_apply (C, NULL, NULL, GrB_IDENTITY_INT64,
                        A, NULL)) ;
                    break ;

                case 1 :
                    s = -1 ;
                    OK (GrB_Matrix_apply (C, NULL, NULL, GrB_AINV_INT64,
                        A, NULL)) ;
                    break ;

                case 2 :
                    // C = (A')', which is the same as C = A
                    OK (GrB_transpose (C, NULL, NULL, A, GrB_DESC_T0)) ;
                    break ;

                case 3 :
                    OK (GrB_Matrix_select_INT64 (C, NULL, NULL,
                        GrB_VALUEGT_INT64, A, 0, NULL)) ;
                    break ;

                case 4 :
                    OK (GrB_Matrix_assign (C, NULL, NULL, A, GrB_ALL, N,
                        GrB_ALL, N, NULL)) ;
                    break ;
            }

            //------------------------------------------------------------------
            // check the results
            //------------------------------------------------------------------

            // C is valid, and uses the integers requested
            check_result (C, s) ;
            OK (GrB_get (C, &bits, GxB_ROWINDEX_INTEGER_BITS)) ;
            CHECK (bits == cbits) ;
            OK (GrB_get (C, &bits, GxB_COLINDEX_INTEGER_BITS)) ;
            CHECK (bits == cbits) ;

            // GrB_apply and GrB_transpose keep the hyper_hash of A
            if (op <= 2)
            {
                CHECK (C->Y != NULL) ;
            }

            // build the hyper_hash of C if it is not present, and check again
            OK (GrB_wait (C, GrB_MATERIALIZE)) ;
            CHECK (C->Y != NULL) ;
            check_result (C, s) ;

            // A has not changed
            CHECK (A->Y != NULL) ;
            check_result (A, 1) ;

            GrB_Matrix_free (&A) ;
            GrB_Matrix_free (&C) ;
        }
    }

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test83:  all tests passed\n\n") ;
}

