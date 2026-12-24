//------------------------------------------------------------------------------
// GB_mex_test81: test GxB_Matrix_sort when P changes its orientation
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// GxB_Matrix_sort returns P by row if the rows are sorted, or by column if the
// columns are sorted, regardless of how P was held on input.  P must then use
// integers that are large enough for its new orientation.

// This triggers a bug in v10.5.3, fixed in v10.6.0.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&A0) ;             \
    GrB_Matrix_free (&A) ;              \
    GrB_Matrix_free (&C) ;              \
    GrB_Matrix_free (&P) ;              \
}

#define NZ 40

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
    GrB_Matrix A0 = NULL, A = NULL, C = NULL, P = NULL ;
    GrB_Index nvals, Ai [NZ], Aj [NZ] ;
    int64_t Ax [NZ], x ;
    GrB_Type ptypes [2] = { GrB_INT64, GrB_UINT64 } ;
    GrB_Index one = 1 ;
    GrB_Index sizes [4] = { 1000, one << 30, one << 33, one << 50 } ;

    //--------------------------------------------------------------------------
    // test with large dimensions and a few entries
    //--------------------------------------------------------------------------

    for (int k = 0 ; k < 12 ; k++)
    {

        //----------------------------------------------------------------------
        // create the entries of A0
        //----------------------------------------------------------------------

        // A0 is 5-by-n, n-by-5, or n-by-n.  It has entries in 4 rows and 10
        // columns if it is 5-by-n, or in 10 rows and 4 columns otherwise.
        GrB_Index n = sizes [k/3] ;
        int shape = k % 3 ;
        GrB_Index nrows = (shape == 0) ? 5 : n ;
        GrB_Index ncols = (shape == 1) ? 5 : n ;
        int e = 0 ;
        for (int a = 0 ; a < 4 ; a++)
        {
            for (int b = 0 ; b < 10 ; b++)
            {
                // 5 entries at the start, and 5 at the end
                GrB_Index big = (b < 5) ? (3*b) : (n - 1 - 7*(b-5)) ;
                GrB_Index small = (shape == 2) ? (n - 1 - a) : (a + 1) ;
                Ai [e] = (shape == 0) ? small : big ;
                Aj [e] = (shape == 0) ? big : small ;
                Ax [e] = (7*a + 3*b*b) % 11 ;       // includes duplicate values
                e++ ;
            }
        }

        OK (GrB_Matrix_new (&A0, GrB_INT64, nrows, ncols)) ;
        OK (GrB_Matrix_build_INT64 (A0, Ai, Aj, Ax, NZ, GrB_PLUS_INT64)) ;

        //----------------------------------------------------------------------
        // sort the rows and columns of A0
        //----------------------------------------------------------------------

        // bit 0: sort the columns, not the rows
        // bit 1: A is held by column, not by row
        // bit 2: C is held by column, not by row
        // bit 3: P is held by column, not by row
        // bit 4: descending sort, not ascending; P is uint64, not int64
        for (int trial = 0 ; trial < 32 ; trial++)
        {
            bool sort_cols = trial & 1 ;
            bool descend = trial & 16 ;
            GrB_Descriptor desc = sort_cols ? GrB_DESC_T0 : NULL ;
            GrB_BinaryOp op = descend ? GrB_GT_INT64 : GrB_LT_INT64 ;

            // C is NULL, C is not aliased with A, or C and A are the same
            for (int C_kind = 0 ; C_kind <= 2 ; C_kind++)
            {
                OK (GrB_Matrix_dup (&A, A0)) ;
                OK (GrB_set (A, (trial & 2) ? GrB_COLMAJOR : GrB_ROWMAJOR,
                    GrB_STORAGE_ORIENTATION_HINT)) ;
                OK (GrB_Matrix_new (&C, GrB_INT64, nrows, ncols)) ;
                OK (GrB_set (C, (trial & 4) ? GrB_COLMAJOR : GrB_ROWMAJOR,
                    GrB_STORAGE_ORIENTATION_HINT)) ;
                OK (GrB_Matrix_new (&P, ptypes [descend], nrows, ncols)) ;
                OK (GrB_set (P, (trial & 8) ? GrB_COLMAJOR : GrB_ROWMAJOR,
                    GrB_STORAGE_ORIENTATION_HINT)) ;

                OK (GxB_Matrix_sort ((C_kind == 0) ? NULL :
                    ((C_kind == 1) ? C : A), P, op, A, desc)) ;

                // check P, and C if present
                GrB_Matrix S = (C_kind == 1) ? C : A ;
                OK (GxB_Matrix_fprint (P, "P", GxB_SILENT, NULL)) ;
                OK (GrB_Matrix_nvals (&nvals, P)) ;
                CHECK (nvals == NZ) ;
                if (C_kind != 0)
                {
                    OK (GxB_Matrix_fprint (S, "S", GxB_SILENT, NULL)) ;
                    OK (GrB_Matrix_nvals (&nvals, S)) ;
                    CHECK (nvals == NZ) ;
                }

                for (int e = 0 ; e < NZ ; e++)
                {
                    // find the final position r of A(i,j) in its row or column
                    GrB_Index *V = sort_cols ? Aj : Ai ;    // vector to sort
                    GrB_Index *K = sort_cols ? Ai : Aj ;    // index in vector
                    GrB_Index r = 0 ;
                    for (int f = 0 ; f < NZ ; f++)
                    {
                        r += (V [f] == V [e]) &&
                            ((descend ? (Ax [f] > Ax [e]) : (Ax [f] < Ax [e]))
                            || (Ax [f] == Ax [e] && K [f] < K [e])) ;
                    }
                    GrB_Index i = sort_cols ? r : V [e] ;
                    GrB_Index j = sort_cols ? V [e] : r ;
                    x = -1 ;
                    OK (GrB_Matrix_extractElement_INT64 (&x, P, i, j)) ;
                    CHECK (x == (int64_t) K [e]) ;
                    if (C_kind != 0)
                    {
                        x = -1 ;
                        OK (GrB_Matrix_extractElement_INT64 (&x, S, i, j)) ;
                        CHECK (x == Ax [e]) ;
                    }
                }

                GrB_Matrix_free (&A) ;
                GrB_Matrix_free (&C) ;
                GrB_Matrix_free (&P) ;
            }
        }
        GrB_Matrix_free (&A0) ;
    }

    //--------------------------------------------------------------------------
    // P keeps its integer hints when its orientation changes
    //--------------------------------------------------------------------------

    OK (GrB_Matrix_new (&A, GrB_INT64, 100, 100)) ;
    OK (GrB_Matrix_setElement_INT64 (A, 9, 1, 98)) ;
    OK (GrB_Matrix_setElement_INT64 (A, 4, 1, 99)) ;
    for (int trial = 0 ; trial < 4 ; trial++)
    {
        int hint, bits ;
        OK (GrB_Matrix_new (&P, GrB_INT64, 100, 100)) ;
        OK (GrB_set (P, (trial & 1) ? GrB_COLMAJOR : GrB_ROWMAJOR,
            GrB_STORAGE_ORIENTATION_HINT)) ;
        OK (GrB_set (P, 32, GxB_ROWINDEX_INTEGER_HINT)) ;
        OK (GrB_set (P, 64, GxB_COLINDEX_INTEGER_HINT)) ;
        OK (GxB_Matrix_sort (NULL, P, GrB_LT_INT64, A,
            (trial & 2) ? GrB_DESC_T0 : NULL)) ;
        OK (GxB_Matrix_fprint (P, "P", GxB_SILENT, NULL)) ;
        OK (GrB_get (P, &hint, GxB_ROWINDEX_INTEGER_HINT)) ;
        CHECK (hint == 32) ;
        OK (GrB_get (P, &bits, GxB_ROWINDEX_INTEGER_BITS)) ;
        CHECK (bits == 32) ;
        OK (GrB_get (P, &hint, GxB_COLINDEX_INTEGER_HINT)) ;
        CHECK (hint == 64) ;
        OK (GrB_get (P, &bits, GxB_COLINDEX_INTEGER_BITS)) ;
        CHECK (bits == 64) ;
        GrB_Matrix_free (&P) ;
    }

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test81:  all tests passed\n\n") ;
}

