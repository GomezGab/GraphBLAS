//------------------------------------------------------------------------------
// GB_mex_test86: run out of memory while a matrix is moved to another arena
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// The content of a matrix A is moved to another arena by:
//
//      GrB_set (A, arena, GxB_ARENA_DATA)
//      GrB_wait (A, GrB_MATERIALIZE), if A was loaded from a Container in
//          another arena
//      GxB_Matrix_set_arenas (&A, arena, arena)
//
// If out of memory, the first two free the content of A but not its header,
// so A is an invalid object that the user application must still free.  The
// last one frees all of A and returns A as NULL.

// This triggers a bug in v10.5.3, fixed in v10.6.0.

#include "GB_mex.h"
#include "GB_mex_errors.h"

#undef  FREE_ALL
#define FREE_ALL                        \
{                                       \
    GrB_Matrix_free (&A) ;              \
    GrB_Matrix_free (&B) ;              \
    GxB_Container_free (&Container) ;   \
}

#define N 100

//------------------------------------------------------------------------------
// create_matrix: create a matrix in the given arena
//------------------------------------------------------------------------------

// kind = 0: hypersparse, with a hyper_hash
// kind = 1: sparse
// kind = 2: bitmap
// kind = 3: full
// kind = 4: sparse, with pending tuples

static GrB_Matrix create_matrix
(
    int kind,
    int arena
)
{
    GrB_Info info ;
    GrB_Matrix A = NULL ;
    int sparsity [5] =
        { GxB_HYPERSPARSE, GxB_SPARSE, GxB_BITMAP, GxB_FULL, GxB_SPARSE } ;
    OK (GxB_Matrix_new_arena (&A, GrB_INT64, N, N, arena, arena)) ;
    OK (GrB_set (A, sparsity [kind], GxB_SPARSITY_CONTROL)) ;
    if (kind == 3)
    {
        OK (GrB_Matrix_assign_INT64 (A, NULL, NULL, 1, GrB_ALL, N, GrB_ALL, N,
            NULL)) ;
    }
    for (int64_t k = 0 ; k < N ; k++)
    {
        OK (GrB_Matrix_setElement_INT64 (A, k, (3*k) % N, 2*(k/4))) ;
    }
    OK (GrB_wait (A, GrB_MATERIALIZE)) ;
    if (kind == 4)
    {
        for (int64_t k = 0 ; k < 10 ; k++)
        {
            OK (GrB_Matrix_setElement_INT64 (A, k, k, 99)) ;
        }
    }
    CHECK (GB_sparsity (A) == sparsity [kind]) ;
    CHECK ((A->Y != NULL) == (kind == 0)) ;
    CHECK ((A->Pending != NULL) == (kind == 4)) ;
    OK (GrB_set (A, "name of A", GrB_NAME)) ;
    return (A) ;
}

//------------------------------------------------------------------------------
// GB_mex_test86 mexFunction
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
    GrB_Matrix A = NULL, B = NULL ;
    GxB_Container Container = NULL ;

    //--------------------------------------------------------------------------
    // move A to another arena, with a limited number of mallocs
    //--------------------------------------------------------------------------

    // method = 0: GrB_set
    // method = 1: GrB_wait
    // method = 2: GxB_Matrix_set_arenas

    for (int kind = 0 ; kind < 5 ; kind++)
    for (int method = 0 ; method < 3 ; method++)
    for (int to_default = 0 ; to_default < 2 ; to_default++)
    {
        int old_arena = to_default ? GB_ARENA_TEST : GrB_DEFAULT ;
        int new_arena = to_default ? GrB_DEFAULT : GB_ARENA_TEST ;
        bool done = false ;
        int tries = 0 ;

        for ( ; !done ; tries++)
        {

            //------------------------------------------------------------------
            // create A
            //------------------------------------------------------------------

            int64_t nmalloc_start = GB_Global_nmalloc_get ( ) ;
            A = create_matrix (kind, old_arena) ;
            if (method == 1)
            {
                // unload A into a Container, and load it into a new matrix A
                // with a different data arena.  All content of A will be moved
                // to its data arena by GrB_wait.
                B = A ;
                A = NULL ;
                OK (GxB_Container_new_arena (&Container, old_arena, old_arena));
                OK (GxB_unload_Matrix_into_Container (B, Container, NULL)) ;
                GrB_Matrix_free (&B) ;
                OK (GxB_Matrix_new_arena (&A, GrB_INT64, N, N, old_arena,
                    new_arena)) ;
                OK (GxB_load_Matrix_from_Container (A, Container, NULL)) ;
                GxB_Container_free (&Container) ;
                int will_wait = false ;
                OK (GrB_get (A, &will_wait, GxB_WILL_WAIT)) ;
                CHECK (will_wait) ;
            }

            //------------------------------------------------------------------
            // move the content of A to the new arena
            //------------------------------------------------------------------

            GB_Global_malloc_debug_count_set (tries) ;
            GB_Global_malloc_debug_set (true) ;
            switch (method)
            {
                default:
                case 0 :
                    info = GrB_Matrix_set_INT32 (A, new_arena, GxB_ARENA_DATA) ;
                    break ;
                case 1 :
                    info = GrB_Matrix_wait (A, GrB_MATERIALIZE) ;
                    break ;
                case 2 :
                    info = GxB_Matrix_set_arenas (&A, new_arena, new_arena) ;
                    break ;
            }
            GB_Global_malloc_debug_set (false) ;

            //------------------------------------------------------------------
            // check the result
            //------------------------------------------------------------------

            if (info == GrB_OUT_OF_MEMORY)
            {
                int64_t nmalloc = GB_Global_nmalloc_get ( ) ;
                if (method == 2)
                {
                    // all of A has been freed
                    CHECK (A == NULL) ;
                    CHECK (nmalloc == nmalloc_start) ;
                }
                else
                {
                    // the header of A has not been freed
                    CHECK (nmalloc > nmalloc_start) ;
                    int expected = GrB_INVALID_OBJECT ;
                    ERR (GrB_Matrix_wait (A, GrB_MATERIALIZE)) ;
                }
            }
            else
            {
                // A is in its new arena, with the same content
                OK (info) ;
                done = true ;
                int arena = -1 ;
                OK (GrB_get (A, &arena, GxB_ARENA_DATA)) ;
                CHECK (arena == new_arena) ;
                CHECK (!GB_arenas_will_wait (A)) ;
                OK (GrB_wait (A, GrB_MATERIALIZE)) ;
                B = create_matrix (kind, old_arena) ;
                OK (GrB_wait (B, GrB_MATERIALIZE)) ;
                CHECK (GB_mx_isequal (A, B, 0)) ;
                GrB_Matrix_free (&B) ;
            }

            // A can always be freed, with no memory leak
            GrB_Matrix_free (&A) ;
            CHECK (GB_Global_nmalloc_get ( ) == nmalloc_start) ;
        }

        // make sure the test ran out of memory at least twice
        CHECK (tries > 2) ;
    }

    //------------------------------------------------------------------------
    // finalize GraphBLAS
    //------------------------------------------------------------------------

    FREE_ALL ;
    GB_mx_put_global (true) ;
    printf ("\nGB_mex_test86:  all tests passed\n\n") ;
}

