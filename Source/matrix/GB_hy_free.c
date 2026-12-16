//------------------------------------------------------------------------------
// GB_hy_free: free A->h and A->Y
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#include "GB.h"

void GB_hy_free                 // free A-h and A->Y of a matrix
(
    GrB_Matrix A                // matrix with content to free
)
{ 

    if (A != NULL)
    {
        // let go of A->h and A->Y: each array is freed unless it is
        // shallow, or shared with another matrix
        GB_cow_drop (A, GB_COW_PTR_H | GB_COW_PTR_Y) ;
    }
}

