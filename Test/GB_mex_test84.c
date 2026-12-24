//------------------------------------------------------------------------------
// GB_mex_test84: test GxB_Matrix_sort and the integer hints of C
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// GxB_Matrix_sort returns C by row if the rows are sorted, or by column if the
// columns are sorted, regardless of how C was held on input.  The row and
// column integer hints of C must not change.

// This triggers a bug in v10.5.3, fixed in v10.6.0.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&A) ;              \
    GrB_Matrix_free (&C) ;              \
    GrB_Matrix_free (&P) ;              \
}

#define N 100
#define NZ 40

//------------------------------------------------------------------------------
// set_hints: set the orientation and integer hints of a matrix
//------------------------------------------------------------------------------

static void set_hints
(
    GrB_Matrix A,
    bool by_col,
    int rhint,
    int chint
)
{
    GrB_Info info ;
    OK (GrB_set (A, by_col ? GrB_COLMAJOR : GrB_ROWMAJOR,
        GrB_STORAGE_ORIENTATION_HINT)) ;
    OK (GrB_set (A, rhint, GxB_ROWINDEX_INTEGER_HINT)) ;
    OK (GrB_set (A, chint, GxB_COLINDEX_INTEGER_HINT)) ;
}

//------------------------------------------------------------------------------
// check_hints: check the integer hints of a matrix, and its integer sizes
//------------------------------------------------------------------------------

static void check_hints
(
    GrB_Matrix A,
    int rhint,
    int chint
)
{
    GrB_Info info ;
    int hint, bits ;
    OK (GxB_Matrix_fprint (A, "A", GxB_SILENT, NULL)) ;
    OK (GrB_get (A, &hint, GxB_ROWINDEX_INTEGER_HINT)) ;
    CHECK (hint == rhint) ;
    OK (GrB_get (A, &hint, GxB_COLINDEX_INTEGER_HINT)) ;
    CHECK (hint == chint) ;
    OK (GrB_get (A, &bits, GxB_ROWINDEX_INTEGER_BITS)) ;
    CHECK (bits == rhint) ;
    OK (GrB_get (A, &bits, GxB_COLINDEX_INTEGER_BITS)) ;
    CHECK (bits == chint) ;
}

//------------------------------------------------------------------------------
// GB_mex_test84 mexFunction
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
    GrB_Matrix A = NULL, C = NULL, P = NULL ;
    GrB_Index nvals, Ai [NZ], Aj [NZ] ;
    int64_t Ax [NZ], x ;

    //--------------------------------------------------------------------------
    // create the entries of A: 5 rows and 8 columns, with duplicate values
    //--------------------------------------------------------------------------

    for (int e = 0 ; e < NZ ; e++)
    {
        Ai [e] = 3 * (e / 8) ;
        Aj [e] = 7 * (e % 8) ;
        Ax [e] = (5*e*e + 3*e) % 11 ;
    }

    //--------------------------------------------------------------------------
    // sort the rows and columns of A
    //--------------------------------------------------------------------------

    // bit 0: sort the columns, not the rows
    // bit 1: A is held by column, not by row
    // bit 2: C is held by column, not by row
    // bit 3: P is held by column, not by row
    // bit 4: the hints of C are 64 (row) and 32 (column), not 32 and 64
    for (int trial = 0 ; trial < 32 ; trial++)
    {
        bool sort_cols = trial & 1 ;
        GrB_Descriptor desc = sort_cols ? GrB_DESC_T0 : NULL ;
        int rhint = (trial & 16) ? 64 : 32 ;
        int chint = (trial & 16) ? 32 : 64 ;

        // C_kind 0: C is NULL, 1: C is not aliased with A, 2: C is A
        for (int C_kind = 0 ; C_kind <= 2 ; C_kind++)
        {
            // either C or P must be present
            for (int with_P = (C_kind == 0) ; with_P <= 1 ; with_P++)
            {

                //--------------------------------------------------------------
                // create A, C, and P
                //--------------------------------------------------------------

                // A and P have different hints than C, unless C is A
                int A_rhint = (C_kind == 2) ? rhint : chint ;
                int A_chint = (C_kind == 2) ? chint : rhint ;
                OK (GrB_Matrix_new (&A, GrB_INT64, N, N)) ;
                set_hints (A, trial & 2, A_rhint, A_chint) ;
                OK (GrB_Matrix_build_INT64 (A, Ai, Aj, Ax, NZ,
                    GrB_PLUS_INT64)) ;
                OK (GrB_Matrix_new (&C, GrB_INT64, N, N)) ;
                set_hints (C, trial & 4, rhint, chint) ;
                OK (GrB_Matrix_new (&P, GrB_INT64, N, N)) ;
                set_hints (P, trial & 8, chint, rhint) ;

                //--------------------------------------------------------------
                // sort
                //--------------------------------------------------------------

                GrB_Matrix S = (C_kind == 0) ? NULL : ((C_kind == 1) ? C : A) ;
                OK (GxB_Matrix_sort (S, with_P ? P : NULL, GrB_LT_INT64, A,
                    desc)) ;

                //--------------------------------------------------------------
                // check the hints and the number of entries
                //--------------------------------------------------------------

                if (S != NULL)
                {
                    check_hints (S, rhint, chint) ;
                    OK (GrB_Matrix_nvals (&nvals, S)) ;
                    CHECK (nvals == NZ) ;
                }
                if (with_P)
                {
                    check_hints (P, chint, rhint) ;
                    OK (GrB_Matrix_nvals (&nvals, P)) ;
                    CHECK (nvals == NZ) ;
                }
                check_hints (A, A_rhint, A_chint) ;

                //--------------------------------------------------------------
                // check the entries
                //--------------------------------------------------------------

                for (int e = 0 ; e < NZ ; e++)
                {
                    // find the final position r of A(i,j) in its row or column
                    GrB_Index *V = sort_cols ? Aj : Ai ;    // vector to sort
                    GrB_Index *K = sort_cols ? Ai : Aj ;    // index in vector
                    GrB_Index r = 0 ;
                    for (int f = 0 ; f < NZ ; f++)
                    {
                        r += (V [f] == V [e]) && ((Ax [f] < Ax [e])
                            || (Ax [f] == Ax [e] && K [f] < K [e])) ;
                    }
                    GrB_Index i = sort_cols ? r : V [e] ;
                    GrB_Index j = sort_cols ? V [e] : r ;
                    if (S != NULL)
                    {
                        x = -1 ;
                        OK (GrB_Matrix_extractElement_INT64 (&x, S, i, j)) ;
                        CHECK (x == Ax [e]) ;
                    }
                    if (with_P)
                    {
                        x = -1 ;
                        OK (GrB_Matrix_extractElement_INT64 (&x, P, i, j)) ;
                        CHECK (x == (int64_t) K [e]) ;
                    }
                }

                GrB_Matrix_free (&A) ;
                GrB_Matrix_free (&C) ;
                GrB_Matrix_free (&P) ;
            }
        }
    }

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test84:  all tests passed\n\n") ;
}

