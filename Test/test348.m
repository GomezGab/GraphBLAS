function test348
%TEST348 test C(:,j1:j2) = A when C has a hyper_hash

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

GB_mex_test82 ;
fprintf ('test348: append vectors to a matrix with a hyper_hash, passed\n') ;

