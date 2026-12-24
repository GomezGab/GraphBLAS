function test346
%TEST346 test removeElement when GB_wait makes the matrix full

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

GB_mex_test80 ;
fprintf ('test346: removeElement from a matrix that becomes full, passed\n') ;

