function test352
%TEST352 test out-of-memory when a matrix is moved to another arena

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

GB_mex_test86 ;
fprintf ('test352: out of memory when moving to another arena, passed\n') ;

