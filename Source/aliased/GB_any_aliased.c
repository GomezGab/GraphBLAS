//------------------------------------------------------------------------------
// GB_any_aliased: determine if two matrices are aliased in any way
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// Returns true if A == B (and not NULL), or if any component of A is a
// shallow view of the same component of B, or the other way around.  NULL
// pointers are not aliased.

// Two different matrices that share a reference-counted array (see
// Source/phybix) are not aliased: an in-place write to either one makes it own
// its arrays first (GB_cow_own), so it can never change the other.  Use
// GB_any_shared to ask whether two matrices hold any array in common.

#include "GB.h"

// true if pointers p1 and p2 are aliased and not NULL
#define GB_POINTER_ALIASED(p1,p2) ((p1) == (p2) && (p1) != NULL)

bool GB_any_aliased             // determine if A and B are aliased
(
    GrB_Matrix A,           // input A matrix
    GrB_Matrix B            // input B matrix
)
{

    //--------------------------------------------------------------------------
    // check the matrices themselves
    //--------------------------------------------------------------------------

    if (A == NULL || B == NULL)
    { 
        // this is not an error condition; NULL pointers are not an alias
        return (false) ;
    }

    if (A == B)
    { 
        return (true) ;
    }

    //--------------------------------------------------------------------------
    // check their content
    //--------------------------------------------------------------------------

    bool aliased = false ;

    if (GB_POINTER_ALIASED (A->h, B->h) && (A->h_shallow || B->h_shallow))
    { 
        aliased = true ;
    }

    if (GB_POINTER_ALIASED (A->p, B->p) && (A->p_shallow || B->p_shallow))
    { 
        aliased = true ;
    }

    if (GB_POINTER_ALIASED (A->b, B->b) && (A->b_shallow || B->b_shallow))
    { 
        aliased = true ;
    }

    if (GB_POINTER_ALIASED (A->i, B->i) && (A->i_shallow || B->i_shallow))
    { 
        aliased = true ;
    }

    if (GB_POINTER_ALIASED (A->x, B->x) && (A->x_shallow || B->x_shallow))
    { 
        aliased = true ;
    }

    if (GB_any_aliased (A->Y, B->Y))
    { 
        // either A->Y or B->Y is shallow, or A->Y and B->Y are two distinct
        // matrices with an array that is shallow in one of them
        aliased = true ;
    }

    //--------------------------------------------------------------------------
    // return result
    //--------------------------------------------------------------------------

    return (aliased) ;
}

//------------------------------------------------------------------------------
// GB_any_shared: determine if two matrices hold any array in common
//------------------------------------------------------------------------------

// Returns true if A == B, or if any of A->[phbix] is the same block as the
// corresponding B->[phbix], whether it is shallow in one of them or shared by
// both through a reference counter.  Unlike GB_any_aliased, this says nothing
// about whether an in-place write to one would change the other (it would not
// for a shared array, which is copied first).  It is for method selection: a
// shared array means the two matrices have the same content there, so a
// method that reads one while rewriting the other gains nothing over a method
// that builds the result from scratch, and can be much slower (see
// GB_accum_mask).

bool GB_any_shared              // true if A and B hold any array in common
(
    GrB_Matrix A,           // input A matrix
    GrB_Matrix B            // input B matrix
)
{
    if (A == NULL || B == NULL)
    { 
        return (false) ;
    }
    if (A == B)
    { 
        return (true) ;
    }
    return (GB_POINTER_ALIASED (A->h, B->h) || GB_POINTER_ALIASED (A->p, B->p)
         || GB_POINTER_ALIASED (A->b, B->b) || GB_POINTER_ALIASED (A->i, B->i)
         || GB_POINTER_ALIASED (A->x, B->x)) ;
}
