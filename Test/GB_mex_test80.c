//------------------------------------------------------------------------------
// GB_mex_test80: test removeElement when GB_wait makes the matrix full
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// If C(i,j) is not found and C has pending tuples, they are assembled and then
// removeElement looks for C(i,j) again.  The matrix or vector can be full at
// this point, or in any other sparsity format.

// This triggers a bug in v10.5.3, fixed in v10.6.0.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&C) ;              \
    GrB_Vector_free (&v) ;              \
}

#define NROWS 10
#define NCOLS 12
#define N 1000

// the value of C(i,j)
#define CIJ(i,j) ((i) + 100 * (j) + 1)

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
    GrB_Matrix C = NULL ;
    GrB_Vector v = NULL ;
    GrB_Index nvals ;
    int64_t x ;
    int nfull = 0 ;

    //--------------------------------------------------------------------------
    // remove one entry from a matrix with all entries present
    //--------------------------------------------------------------------------

    // The entries are created in reverse order.  The first nwait entries are
    // assembled and the rest are left as pending tuples.  C(irem,jrem) is a
    // pending tuple for the first three cases of (irem,jrem), and it has
    // already been assembled in the last case, if nwait > 0.

    int waits [4] = { 0, 1, 10, 60 } ;
    int irems [4] = { 0, 3, NROWS-1, NROWS-1 } ;
    int jrems [4] = { 0, 2, 0,       NCOLS-1 } ;
    int sparsity [5] = { GxB_AUTO_SPARSITY, GxB_HYPERSPARSE, GxB_SPARSE,
        GxB_FULL, GxB_FULL + GxB_SPARSE } ;

    for (int csc = 0 ; csc <= 1 ; csc++)
    {
        for (int s = 0 ; s < 5 ; s++)
        {
            for (int w = 0 ; w < 4 ; w++)
            {
                for (int r = 0 ; r < 4 ; r++)
                {

                    //----------------------------------------------------------
                    // create C with all entries present
                    //----------------------------------------------------------

                    OK (GrB_Matrix_new (&C, GrB_INT64, NROWS, NCOLS)) ;
                    OK (GrB_set (C, csc ? GrB_COLMAJOR : GrB_ROWMAJOR,
                        GrB_STORAGE_ORIENTATION_HINT)) ;
                    OK (GrB_set (C, sparsity [s], GxB_SPARSITY_CONTROL)) ;
                    int k = 0 ;
                    for (int i = NROWS-1 ; i >= 0 ; i--)
                    {
                        for (int j = NCOLS-1 ; j >= 0 ; j--)
                        {
                            OK (GrB_Matrix_setElement_INT64 (C, CIJ (i,j),
                                i, j)) ;
                            if (++k == waits [w])
                            {
                                OK (GrB_wait (C, GrB_MATERIALIZE)) ;
                            }
                        }
                    }

                    //----------------------------------------------------------
                    // remove C(irem,jrem), twice
                    //----------------------------------------------------------

                    // The second time, C(irem,jrem) is not present, and this
                    // does nothing.
                    int irem = irems [r] ;
                    int jrem = jrems [r] ;
                    OK (GrB_Matrix_removeElement (C, irem, jrem)) ;
                    OK (GrB_Matrix_removeElement (C, irem, jrem)) ;

                    //----------------------------------------------------------
                    // check the result
                    //----------------------------------------------------------

                    OK (GrB_Matrix_nvals (&nvals, C)) ;
                    CHECK (nvals == NROWS * NCOLS - 1) ;
                    for (int i = 0 ; i < NROWS ; i++)
                    {
                        for (int j = 0 ; j < NCOLS ; j++)
                        {
                            info = GrB_Matrix_extractElement_INT64 (&x, C, i,j);
                            if (i == irem && j == jrem)
                            {
                                CHECK (info == GrB_NO_VALUE) ;
                            }
                            else
                            {
                                CHECK (info == GrB_SUCCESS) ;
                                CHECK (x == CIJ (i,j)) ;
                            }
                        }
                    }

                    //----------------------------------------------------------
                    // put it back: C may become full again
                    //----------------------------------------------------------

                    OK (GrB_Matrix_setElement_INT64 (C, CIJ (irem,jrem),
                        irem, jrem)) ;
                    OK (GrB_wait (C, GrB_MATERIALIZE)) ;
                    OK (GrB_Matrix_nvals (&nvals, C)) ;
                    CHECK (nvals == NROWS * NCOLS) ;
                    nfull += GB_IS_FULL (C) ;
                    GrB_Matrix_free (&C) ;
                }
            }
        }
    }

    //--------------------------------------------------------------------------
    // remove one entry from a vector with all entries present
    //--------------------------------------------------------------------------

    int vwaits [4] = { 0, 1, 5, 500 } ;
    int vrems [3] = { 0, 77, N-1 } ;

    for (int s = 0 ; s < 5 ; s++)
    {
        for (int w = 0 ; w < 4 ; w++)
        {
            for (int r = 0 ; r < 3 ; r++)
            {

                // create v with all entries present
                OK (GrB_Vector_new (&v, GrB_INT64, N)) ;
                if (sparsity [s] != GxB_HYPERSPARSE)
                {
                    // a vector is never hypersparse
                    OK (GrB_set (v, sparsity [s], GxB_SPARSITY_CONTROL)) ;
                }
                int k = 0 ;
                for (int i = N-1 ; i >= 0 ; i--)
                {
                    OK (GrB_Vector_setElement_INT64 (v, CIJ (i,0), i)) ;
                    if (++k == vwaits [w])
                    {
                        OK (GrB_wait (v, GrB_MATERIALIZE)) ;
                    }
                }

                // remove v(irem), twice
                int irem = vrems [r] ;
                OK (GrB_Vector_removeElement (v, irem)) ;
                OK (GrB_Vector_removeElement (v, irem)) ;

                // check the result
                OK (GrB_Vector_nvals (&nvals, v)) ;
                CHECK (nvals == N-1) ;
                for (int i = 0 ; i < N ; i++)
                {
                    info = GrB_Vector_extractElement_INT64 (&x, v, i) ;
                    if (i == irem)
                    {
                        CHECK (info == GrB_NO_VALUE) ;
                    }
                    else
                    {
                        CHECK (info == GrB_SUCCESS) ;
                        CHECK (x == CIJ (i,0)) ;
                    }
                }
                GrB_Vector_free (&v) ;
            }
        }
    }

    // make sure the test includes full matrices
    CHECK (nfull > 0) ;

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test80:  all tests passed\n\n") ;
}

