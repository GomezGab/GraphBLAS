//------------------------------------------------------------------------------
// GB_cow_ptr.h: bit mask of the phybix arrays, for the GB_cow_* methods
//------------------------------------------------------------------------------

// SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2025, All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

//------------------------------------------------------------------------------

// In its own file because the CUDA JIT kernels need it for the
// GB_cow_adopt_new callback.  See Source/cow/GB_cow.h.

#ifndef GB_COW_PTR_H_INCLUDED
#define GB_COW_PTR_H_INCLUDED

#define GB_COW_PTR_P      1
#define GB_COW_PTR_H      2
#define GB_COW_PTR_Y      4
#define GB_COW_PTR_B      8
#define GB_COW_PTR_I      16
#define GB_COW_PTR_X      32
#define GB_COW_PTR_PHBIX  59
#define GB_COW_PTR_PHYBIX 63

#endif

