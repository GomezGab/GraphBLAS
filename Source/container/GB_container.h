//------------------------------------------------------------------------------
// GB_container.h: Container methods
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

#ifndef GB_CONTAINER_H
#define GB_CONTAINER_H

#include "GB.h"

// ensure a Container->component exists and is valid:
#define GB_CHECK_COMPONENT(Container,component,type,header_arena,data_arena)  \
    if (Container->component == NULL)                                         \
    {                                                                         \
        GB_OK (GB_container_component_new (&(Container->component), type,     \
            header_arena, data_arena)) ;                                      \
    }                                                                         \
    GB_RETURN_IF_INVALID (Container->component) ;                             \
    ASSERT_VECTOR_OK (Container->component, "Container component", GB0) ;

// ensure all Container->[phbix] exist and are valid:
#define GB_CHECK_CONTAINER(Container,header_arena,data_arena)                 \
    GB_CHECK_COMPONENT (Container, p, GrB_UINT32, header_arena, data_arena) ; \
    GB_CHECK_COMPONENT (Container, h, GrB_UINT32, header_arena, data_arena) ; \
    GB_CHECK_COMPONENT (Container, b, GrB_INT8  , header_arena, data_arena) ; \
    GB_CHECK_COMPONENT (Container, i, GrB_UINT32, header_arena, data_arena) ; \
    GB_CHECK_COMPONENT (Container, x, GrB_BOOL  , header_arena, data_arena) ;

GrB_Info GB_vector_load
(
    // input/output:
    GrB_Vector V,           // vector to load from the C array X
    void **X,               // numerical array to load into V
    // input:
    GrB_Type type,          // type of X
    uint64_t n,             // # of entries in X
    uint64_t X_mem,         // memsize of X in bytes (>= n*(sizeof the type))
                            // and arena
    bool readonly           // if true, X is treated as readonly
) ;

GrB_Info GB_vector_unload
(
    // input/output:
    GrB_Vector V,           // vector to unload
    void **X,               // numerical array to unload from V
    // output:
    GrB_Type *type,         // type of X
    uint64_t *n,            // # of entries in X
    uint64_t *X_mem,        // memsize of X in bytes (>= n*(sizeof the type))
                            // and arena
    bool *readonly,         // if true, X is treated as readonly
    GB_Werk Werk
) ;

// GB_vector_load_from: the same as GB_vector_load, except that the content of
// V comes from an array of a matrix A instead of a raw C array.  The array is
// moved from A into V->x, with its reference counter if it has one, and
// becomes absent in A.  The read-only flag of the array moves with it.
void GB_vector_load_from
(
    // input/output:
    GrB_Vector V,           // vector to load
    GrB_Matrix A,           // matrix that gives up one of its arrays
    // input:
    int which,              // a single array of A, not GB_COW_PTR_Y
    GrB_Type type,          // type of the array
    uint64_t n              // # of entries in the array
) ;

// GB_vector_unload_into: the same as GB_vector_unload, except that V->x is
// moved into an array of a matrix A instead of being returned as a raw C
// array.  The reference counter and read-only flag move with it.
GrB_Info GB_vector_unload_into
(
    // input/output:
    GrB_Vector V,           // vector to unload
    GrB_Matrix A,           // matrix that receives V->x as one of its arrays
    // input:
    int which,              // a single array of A, not GB_COW_PTR_Y
    // output:
    GrB_Type *type,         // type of V
    uint64_t *n,            // # of entries in V
    GB_Werk Werk
) ;

GrB_Info GB_unload_into_container   // GrB_Matrix -> GxB_Container
(
    GrB_Matrix A,               // matrix to unload into the Container
    GxB_Container Container,    // Container to hold the contents of A
    GB_Werk Werk
) ;

GrB_Info GB_load_from_container // GxB_Container -> GrB_Matrix
(
    GrB_Matrix A,               // matrix to load from the Container
    GxB_Container Container,    // Container with contents to load into A
    GB_Werk Werk
) ;

void GB_vector_reset    // clear almost all prior content; making V length 0
(
    GrB_Vector V
) ;

GrB_Info GB_container_component_new
(
    // output:
    GrB_Vector *component,
    // inputs
    GrB_Type type,
    int header_arena,
    int data_arena
) ;

#endif

