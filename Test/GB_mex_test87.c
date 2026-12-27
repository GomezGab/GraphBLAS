//------------------------------------------------------------------------------
// GB_mex_test87: test apply and transpose when A must move to its data arena
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// GrB_apply, and GrB_transpose if A is not to be transposed, construct T as a
// shallow copy of A.  If C or M are aliased with A, and A is jumbled, then C or
// M are sorted in GB_accum_mask while T is still in use.  This must not move
// the content of A to another arena, since that would free A->p, A->h, and
// A->Y, which are shared with T.  The content of A is not in its data arena if
// A is loaded from a Container in a different arena.

// Each result is compared with the same method when A is not jumbled and when
// all of its content is in its data arena.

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
    GxB_Container_free (&Container) ;   \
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
    GxB_Container Container = NULL ;

    //--------------------------------------------------------------------------
    // create the test matrices
    //--------------------------------------------------------------------------

    // B is sparse with some empty rows, and P is a permutation matrix
    OK (GrB_Matrix_new (&B, GrB_INT64, N, N)) ;
    OK (GrB_Matrix_new (&P, GrB_BOOL, N, N)) ;
    OK (GrB_set (B, GrB_ROWMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    OK (GrB_set (P, GrB_ROWMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
    for (int k = 0 ; k < 125 ; k++)
    {
        OK (GrB_Matrix_setElement_INT64 (B, k+1, 2*(k % 25),
            (k*11 + k/7) % N)) ;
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
    // C<M> += op (A), where A [0] is jumbled and not in its data arena
    //--------------------------------------------------------------------------

    // c_kind = 0: C is aliased with A
    // c_kind = 1: C has only pending tuples, and many more than nnz (A), so
    //             that GB_add uses the mask if it is A

    // m_kind = 0: no mask
    // m_kind = 1: C<M>
    // m_kind = 2: C<!M>
    // m_kind = 3: C<A>, with the mask aliased with A

    for (int to_default = 0 ; to_default < 2 ; to_default++)
    for (int hyper = 0 ; hyper < 2 ; hyper++)
    for (int c_kind = 0 ; c_kind < 2 ; c_kind++)
    for (int m_kind = 0 ; m_kind < 4 ; m_kind++)
    for (int replace = 0 ; replace < 2 ; replace++)
    for (int use_accum = 0 ; use_accum < 2 ; use_accum++)
    for (int op = 0 ; op < 4 ; op++)
    {
        int old_arena = to_default ? GB_ARENA_TEST : GrB_DEFAULT ;
        int new_arena = to_default ? GrB_DEFAULT : GB_ARENA_TEST ;

        for (int k = 0 ; k < 2 ; k++)
        {

            //------------------------------------------------------------------
            // A [k] = B*P, which is jumbled
            //------------------------------------------------------------------

            OK (GxB_Matrix_new_arena (&(A [k]), GrB_INT64, N, N,
                GB_ARENA_TEST, old_arena)) ;
            OK (GrB_set (A [k], GrB_ROWMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
            OK (GrB_set (A [k], hyper ? GxB_HYPERSPARSE : GxB_SPARSE,
                GxB_SPARSITY_CONTROL)) ;
            OK (GrB_Descriptor_new (&desc)) ;
            OK (GrB_set (desc, GxB_AxB_HASH, GxB_AxB_METHOD)) ;
            OK (GrB_mxm (A [k], NULL, NULL, GxB_ANY_FIRST_INT64, B, P, desc)) ;
            OK (GrB_Descriptor_free (&desc)) ;

            //------------------------------------------------------------------
            // change the data arena of A [k], but do not move its content
            //------------------------------------------------------------------

            OK (GxB_Container_new_arena (&Container, old_arena, old_arena)) ;
            OK (GxB_unload_Matrix_into_Container (A [k], Container, NULL)) ;
            OK (GrB_set (A [k], new_arena, GxB_ARENA_DATA)) ;
            OK (GxB_load_Matrix_from_Container (A [k], Container, NULL)) ;
            GxB_Container_free (&Container) ;
            if (k == 1)
            {
                // sort A [1] and move its content to its data arena
                OK (GrB_wait (A [k], GrB_MATERIALIZE)) ;
            }
            CHECK (A [k]->jumbled == (k == 0)) ;
            CHECK (GB_arenas_will_wait (A [k]) == (k == 0)) ;
            CHECK (GB_IS_HYPERSPARSE (A [k]) == (hyper == 1)) ;

            //------------------------------------------------------------------
            // create C [k]
            //------------------------------------------------------------------

            GrB_Matrix Ck = A [k] ;
            if (c_kind == 1)
            {
                OK (GrB_Matrix_new (&(C [k]), GrB_INT64, N, N)) ;
                Ck = C [k] ;
                OK (GrB_set (Ck, GrB_ROWMAJOR, GrB_STORAGE_ORIENTATION_HINT)) ;
                OK (GrB_set (Ck, GxB_SPARSE, GxB_SPARSITY_CONTROL)) ;
                for (int t = 0 ; t < 1500 ; t++)
                {
                    OK (GrB_Matrix_setElement_INT64 (Ck, t, (t*13) % N,
                        (t*31 + t/50) % N)) ;
                }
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
                default:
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
        if (c_kind == 1)
        {
            CHECK (GB_mx_isequal (C [0], C [1], 0)) ;
        }

        for (int k = 0 ; k < 2 ; k++)
        {
            GrB_Matrix_free (&(A [k])) ;
            GrB_Matrix_free (&(C [k])) ;
        }
    }

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test87:  all tests passed\n\n") ;
}

