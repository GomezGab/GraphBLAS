//------------------------------------------------------------------------------
// GB_mex_test79: test apply and transpose when A is jumbled
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// GrB_apply, and GrB_transpose if A is not to be transposed, construct T as a
// shallow copy of A.  If A is jumbled, so is T, and T must not be sorted in
// GB_accum_mask while it shares its pattern with A.  The same holds if C or M
// are aliased with A, since sorting C or M also sorts the pattern of T.

// Each result is compared with the same method when A is not jumbled.

// This triggers a bug in v10.5.3, fixed in v10.6.0.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    for (int k = 0 ; k < 2 ; k++)       \
    {                                   \
        GrB_Matrix_free (&(A [k])) ;    \
        GrB_Matrix_free (&(C [k])) ;    \
    }                                   \
    GrB_Matrix_free (&B) ;              \
    GrB_Matrix_free (&P) ;              \
    GrB_Matrix_free (&M) ;              \
    GrB_Descriptor_free (&desc) ;       \
}

#define N 50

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
    GrB_Matrix A [2] = { NULL, NULL }, C [2] = { NULL, NULL } ;
    GrB_Matrix B = NULL, P = NULL, M = NULL ;
    GrB_Descriptor desc = NULL ;
    int njumbled = 0 ;

    //--------------------------------------------------------------------------
    // create the test matrices
    //--------------------------------------------------------------------------

    // B is sparse, and P is a permutation matrix
    OK (GrB_Matrix_new (&B, GrB_INT64, N, N)) ;
    OK (GrB_Matrix_new (&P, GrB_BOOL, N, N)) ;
    OK (GrB_set (B, GrB_ROWMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    OK (GrB_set (P, GrB_ROWMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    for (int k = 0 ; k < 125 ; k++)
    {
        OK (GrB_Matrix_setElement_INT64 (B, k+1, (k*37) % N, (k*11 + k/7) % N));
    }
    for (int k = 0 ; k < N ; k++)
    {
        OK (GrB_Matrix_setElement_BOOL (P, true, k, (k*23 + 5) % N)) ;
    }
    OK (GrB_wait (B, GrB_MATERIALIZE)) ;
    OK (GrB_wait (P, GrB_MATERIALIZE)) ;

    // M is sparse
    OK (GrB_Matrix_new (&M, GrB_BOOL, N, N)) ;
    OK (GrB_set (M, GrB_ROWMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    for (int k = 0 ; k < 700 ; k++)
    {
        OK (GrB_Matrix_setElement_BOOL (M, true, (k*13) % N, (k*7 + k/9) % N)) ;
    }
    OK (GrB_wait (M, GrB_MATERIALIZE)) ;

    //--------------------------------------------------------------------------
    // C<M> += op (A), where A [0] is jumbled and A [1] is not
    //--------------------------------------------------------------------------

    // c_kind = 0: C is aliased with A
    // c_kind = 1: C is sparse with fewer entries than A
    // c_kind = 2: C is sparse with more entries than A
    // c_kind = 3: C is bitmap
    // c_kind = 4: C is full

    // m_kind = 0: no mask
    // m_kind = 1: C<M>
    // m_kind = 2: C<!M>
    // m_kind = 3: C<A>, with the mask aliased with A

    for (int hyper = 0 ; hyper < 2 ; hyper++)
    for (int c_kind = 0 ; c_kind < 5 ; c_kind++)
    for (int m_kind = 0 ; m_kind < 4 ; m_kind++)
    for (int replace = 0 ; replace < 2 ; replace++)
    for (int use_accum = 0 ; use_accum < 2 ; use_accum++)
    for (int op = 0 ; op < 4 ; op++)
    {
        for (int k = 0 ; k < 2 ; k++)
        {

            //------------------------------------------------------------------
            // A [k] = B*P, which is jumbled
            //------------------------------------------------------------------

            OK (GrB_Matrix_new (&(A [k]), GrB_INT64, N, N)) ;
            OK (GrB_set (A [k], GrB_ROWMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
            OK (GrB_set (A [k], hyper ? GxB_HYPERSPARSE : GxB_SPARSE,
                GxB_SPARSITY_CONTROL)) ;
            OK (GrB_Descriptor_new (&desc)) ;
            OK (GrB_set (desc, GxB_AxB_HASH, GxB_AxB_METHOD)) ;
            OK (GrB_mxm (A [k], NULL, NULL, GxB_ANY_FIRST_INT64, B, P, desc)) ;
            OK (GrB_Descriptor_free (&desc)) ;
            if (k == 0)
            {
                njumbled += A [k]->jumbled ;
            }
            else
            {
                // sort A [1]
                OK (GrB_wait (A [k], GrB_MATERIALIZE)) ;
                CHECK (!A [k]->jumbled) ;
            }

            //------------------------------------------------------------------
            // create C [k]
            //------------------------------------------------------------------

            GrB_Matrix Ck = A [k] ;
            if (c_kind > 0)
            {
                int cnz = (c_kind == 1) ? 20 : 1500 ;
                OK (GrB_Matrix_new (&(C [k]), GrB_INT64, N, N)) ;
                Ck = C [k] ;
                OK (GrB_set (Ck, GrB_ROWMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
                OK (GrB_set (Ck, (c_kind == 4) ? GxB_FULL :
                    ((c_kind == 3) ? GxB_BITMAP : GxB_SPARSE),
                    GxB_SPARSITY_CONTROL)) ;
                if (c_kind == 4)
                {
                    OK (GrB_Matrix_assign_INT64 (Ck, NULL, NULL, 1, GrB_ALL, N,
                        GrB_ALL, N, NULL)) ;
                }
                for (int t = 0 ; t < cnz ; t++)
                {
                    OK (GrB_Matrix_setElement_INT64 (Ck, t, (t*13) % N,
                        (t*31 + t/9) % N)) ;
                }
                OK (GrB_wait (Ck, GrB_MATERIALIZE)) ;
            }

            //------------------------------------------------------------------
            // C<M> += op (A)
            //------------------------------------------------------------------

            GrB_BinaryOp accum = use_accum ? GrB_PLUS_INT64 : NULL ;
            GrB_Matrix Mask = (m_kind == 0) ? NULL :
                ((m_kind == 3) ? A [k] : M) ;
            OK (GrB_Descriptor_new (&desc)) ;
            OK (GrB_set (desc, (m_kind == 2) ? GrB_COMP_STRUCTURE :
                GrB_STRUCTURE, GrB_MASK)) ;
            if (replace)
            {
                OK (GrB_set (desc, GrB_REPLACE, GrB_OUTP)) ;
            }
            switch (op)
            {
                case 0 :    // T->x is not shared with A
                    OK (GrB_Matrix_apply (Ck, Mask, accum, GrB_AINV_INT64,
                        A [k], desc)) ;
                    break ;
                case 1 :    // T->x is shared with A
                    OK (GrB_Matrix_apply (Ck, Mask, accum, GrB_IDENTITY_INT64,
                        A [k], desc)) ;
                    break ;
                case 2 :    // T->x depends on the pattern of A
                    OK (GrB_Matrix_apply_IndexOp_INT64 (Ck, Mask, accum,
                        GrB_COLINDEX_INT64, A [k], 3, desc)) ;
                    break ;
                case 3 :    // T is a shallow copy of A
                    OK (GrB_set (desc, GrB_TRAN, GrB_INP0)) ;
                    OK (GrB_transpose (Ck, Mask, accum, A [k], desc)) ;
                    break ;
            }
            OK (GrB_Descriptor_free (&desc)) ;
            OK (GrB_wait (Ck, GrB_MATERIALIZE)) ;
            OK (GrB_wait (A [k], GrB_MATERIALIZE)) ;
        }

        //----------------------------------------------------------------------
        // check the results
        //----------------------------------------------------------------------

        // A must not be modified, unless it is aliased with C
        CHECK (GB_mx_isequal (A [0], A [1], 0)) ;
        if (c_kind > 0)
        {
            CHECK (GB_mx_isequal (C [0], C [1], 0)) ;
        }

        for (int k = 0 ; k < 2 ; k++)
        {
            GrB_Matrix_free (&(A [k])) ;
            GrB_Matrix_free (&(C [k])) ;
        }
    }

    // make sure the test uses jumbled matrices
    CHECK (njumbled > 0) ;

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test79:  all tests passed\n\n") ;
}

