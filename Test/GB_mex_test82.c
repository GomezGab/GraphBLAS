//------------------------------------------------------------------------------
// GB_mex_test82: test C(:,j1:j2) = A when C has a hyper_hash
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// If C is hypersparse and j1-1 is the last vector in its hyperlist, then
// C(:,j1:j2) = A appends the vectors of A to C (assign method 26).  The
// hyper_hash C->Y does not include the new vectors, so it cannot be kept.

// This triggers a bug in v10.5.3, fixed in v10.6.0.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&A) ;              \
    GrB_Matrix_free (&C) ;              \
    GrB_Vector_free (&u) ;              \
}

// C is N-by-N
#define N 10000

//------------------------------------------------------------------------------
// check_result: check all entries of C
//------------------------------------------------------------------------------

// Each vector k in the range 0 to nvec-1 has two entries, in positions k+5 and
// k+500, with values k+1 and -k.

static void check_result
(
    GrB_Matrix C,
    bool by_col,        // true if the vectors are columns, false if rows
    int nvec            // # of vectors in C
)
{
    GrB_Info info ;
    GrB_Index nvals ;
    int64_t x ;
    OK (GxB_Matrix_fprint (C, "C", GxB_SILENT, NULL)) ;
    OK (GrB_Matrix_nvals (&nvals, C)) ;
    CHECK (nvals == 2*nvec) ;
    for (int k = 0 ; k < nvec ; k++)
    {
        x = 0 ;
        OK (GrB_Matrix_extractElement_INT64 (&x, C,
            by_col ? (k+5) : k, by_col ? k : (k+5))) ;
        CHECK (x == k+1) ;
        x = 0 ;
        OK (GrB_Matrix_extractElement_INT64 (&x, C,
            by_col ? (k+500) : k, by_col ? k : (k+500))) ;
        CHECK (x == -k) ;
    }
    // the next vector is empty
    info = GrB_Matrix_extractElement_INT64 (&x, C,
        by_col ? (nvec+5) : nvec, by_col ? nvec : (nvec+5)) ;
    CHECK (info == GrB_NO_VALUE) ;
}

//------------------------------------------------------------------------------
// GB_mex_test82 mexFunction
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
    GrB_Vector u = NULL ;

    for (int by_col = 0 ; by_col <= 1 ; by_col++)
    {

        //----------------------------------------------------------------------
        // create C with 20 vectors, and its hyper_hash
        //----------------------------------------------------------------------

        int nvec = 20 ;
        OK (GrB_Matrix_new (&C, GrB_INT64, N, N)) ;
        OK (GrB_set (C, by_col ? GrB_COLMAJOR : GrB_ROWMAJOR,
            GrB_STORAGE_ORIENTATION_HINT)) ;
        for (int k = 0 ; k < nvec ; k++)
        {
            OK (GrB_Matrix_setElement_INT64 (C, k+1,
                by_col ? (k+5) : k, by_col ? k : (k+5))) ;
            OK (GrB_Matrix_setElement_INT64 (C, -k,
                by_col ? (k+500) : k, by_col ? k : (k+500))) ;
        }
        OK (GrB_wait (C, GrB_MATERIALIZE)) ;
        check_result (C, by_col, nvec) ;

        //----------------------------------------------------------------------
        // append 1 to 4 vectors at a time
        //----------------------------------------------------------------------

        for (int nnew = 1 ; nnew <= 4 ; nnew++)
        {

            // the test requires C to be hypersparse, with a hyper_hash
            CHECK (GB_IS_HYPERSPARSE (C)) ;
            CHECK (C->Y != NULL) ;

            if (nnew == 1)
            {
                // C(:,nvec) = u or C(nvec,:) = u
                OK (GrB_Vector_new (&u, GrB_INT64, N)) ;
                OK (GrB_Vector_setElement_INT64 (u, nvec+1, nvec+5)) ;
                OK (GrB_Vector_setElement_INT64 (u, -nvec, nvec+500)) ;
                if (by_col)
                {
                    OK (GrB_Col_assign (C, NULL, NULL, u, GrB_ALL, N, nvec,
                        NULL)) ;
                }
                else
                {
                    OK (GrB_Row_assign (C, NULL, NULL, u, nvec, GrB_ALL, N,
                        NULL)) ;
                }
                GrB_Vector_free (&u) ;
            }
            else
            {
                // C(:,nvec:nvec+nnew-1) = A or C(nvec:nvec+nnew-1,:) = A
                GrB_Index Range [2] = { nvec, nvec+nnew-1 } ;
                OK (GrB_Matrix_new (&A, GrB_INT64,
                    by_col ? N : nnew, by_col ? nnew : N)) ;
                OK (GrB_set (A, by_col ? GrB_COLMAJOR : GrB_ROWMAJOR,
                    GrB_STORAGE_ORIENTATION_HINT)) ;
                for (int k = 0 ; k < nnew ; k++)
                {
                    int j = nvec + k ;
                    OK (GrB_Matrix_setElement_INT64 (A, j+1,
                        by_col ? (j+5) : k, by_col ? k : (j+5))) ;
                    OK (GrB_Matrix_setElement_INT64 (A, -j,
                        by_col ? (j+500) : k, by_col ? k : (j+500))) ;
                }
                if (by_col)
                {
                    OK (GrB_Matrix_assign (C, NULL, NULL, A, GrB_ALL, N,
                        Range, GxB_RANGE, NULL)) ;
                }
                else
                {
                    OK (GrB_Matrix_assign (C, NULL, NULL, A, Range, GxB_RANGE,
                        GrB_ALL, N, NULL)) ;
                }
                GrB_Matrix_free (&A) ;
            }

            // check C, build its hyper_hash again, and check C again
            nvec += nnew ;
            check_result (C, by_col, nvec) ;
            OK (GrB_wait (C, GrB_MATERIALIZE)) ;
            check_result (C, by_col, nvec) ;
        }

        GrB_Matrix_free (&C) ;
    }

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test82:  all tests passed\n\n") ;
}

