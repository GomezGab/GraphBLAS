//------------------------------------------------------------------------------
// GB_mex_ewise_alias8: C<A> = A+A with eWiseAdd or eWiseUnion
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// The same matrix A is used for the mask and both inputs.  GxB_eWiseUnion is
// used if alpha and beta are present, or GrB_eWiseAdd otherwise.

#include "GB_mex.h"

#define USAGE "C = GB_mex_ewise_alias8 (C, op, A, desc, alpha, beta)"

#define FREE_ALL                            \
{                                           \
    GrB_Matrix_free_(&A) ;                  \
    GrB_Matrix_free_(&C) ;                  \
    GrB_Scalar_free_(&alpha) ;              \
    GrB_Scalar_free_(&beta) ;               \
    GrB_Descriptor_free_(&desc) ;           \
    GB_mx_put_global (true) ;               \
}

void mexFunction
(
    int nargout,
    mxArray *pargout [ ],
    int nargin,
    const mxArray *pargin [ ]
)
{

    bool malloc_debug = GB_mx_get_global (true) ;
    GrB_Matrix C = NULL, A = NULL ;
    GrB_Scalar alpha = NULL, beta = NULL ;
    GrB_Descriptor desc = NULL ;

    // check inputs
    if (nargout > 1 || !(nargin == 4 || nargin == 6))
    {
        mexErrMsgTxt ("Usage: " USAGE) ;
    }

    // get C (make a deep copy)
    #define GET_DEEP_COPY \
    C = GB_mx_mxArray_to_Matrix (pargin [0], "C input", true, true) ;
    #define FREE_DEEP_COPY GrB_Matrix_free_(&C) ;
    GET_DEEP_COPY ;
    if (C == NULL)
    {
        FREE_ALL ;
        mexErrMsgTxt ("C failed") ;
    }

    // get op
    bool user_complex = (Complex != GxB_FC64) && (C->type == Complex) ;
    GrB_BinaryOp op ;
    if (!GB_mx_mxArray_to_BinaryOp (&op, pargin [1], "op",
        C->type, user_complex) || op == NULL)
    {
        FREE_ALL ;
        mexErrMsgTxt ("op failed") ;
    }

    // get A (shallow copy)
    A = GB_mx_mxArray_to_Matrix (pargin [2], "A input", false, true) ;
    if (A == NULL)
    {
        FREE_ALL ;
        mexErrMsgTxt ("A failed") ;
    }

    // get desc
    if (!GB_mx_mxArray_to_Descriptor (&desc, pargin [3], "desc"))
    {
        FREE_ALL ;
        mexErrMsgTxt ("desc failed") ;
    }

    if (nargin == 6)
    {
        // C<A> = A+A with set union
        alpha = GB_mx_get_Scalar (pargin [4]) ;
        beta  = GB_mx_get_Scalar (pargin [5]) ;
        if (alpha == NULL || beta == NULL)
        {
            FREE_ALL ;
            mexErrMsgTxt ("alpha or beta failed") ;
        }
        METHOD (GxB_Matrix_eWiseUnion (C, A, NULL, op, A, alpha, A, beta,
            desc)) ;
    }
    else
    {
        // C<A> = A+A
        METHOD (GrB_Matrix_eWiseAdd_BinaryOp_(C, A, NULL, op, A, A, desc)) ;
    }

    // return C as a struct and free the GraphBLAS C
    pargout [0] = GB_mx_Matrix_to_mxArray (&C, "C output", true) ;

    FREE_ALL ;
}
