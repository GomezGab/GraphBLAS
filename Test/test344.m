function test344
%TEST344 C<A,struct> = A op A for eWiseAdd and eWiseUnion, with typecasting

% SuiteSparse:GraphBLAS, Timothy A. Davis, (c) 2017-2026, All Rights Reserved.
% SPDX-License-Identifier: Apache-2.0

% If M, A, and B are the same sparse matrix and M is structural, Method 13 in
% GB_add_sparse_M_sparse is used.  In v10.5.3 and earlier, it used a single
% value for both inputs of the operator, with the type of the first one.  That
% value was not computed for the SECOND operator in the generic kernel, and it
% has the wrong type if the operator has inputs of different types (bshift).

fprintf ('test344 --------------- C<A,struct> = A op A\n') ;

rng ('default') ;
save_jit = GB_mex_jit_control ;
desc = struct ('mask', 'structural') ;
n = 40 ;

% no vector of A is full
X = ceil (30 * sprand (n, n, 0.3)) ;
X (X > 20) = 300 ;      % too large for int8
A.sparsity = 2 ;        % sparse

ops = { 'first', 'second', 'plus', 'minus', 'bshift' } ;
types = { 'int64', 'uint16', 'double' } ;

for jit = [0 save_jit]
    GB_mex_jit_control (jit) ;
    for iso = [false true]
        A.iso = iso ;
        A.matrix = X ;
        if (iso)
            A.matrix = 300 * spones (X) ;
        end
        for k1 = 1:length (ops)
            op.opname = ops {k1} ;
            for k2 = 1:length (types)
                op.optype = types {k2} ;
                if (isequal (op.opname, 'bshift') && k2 == 3)
                    continue ;
                end
                C.matrix = sparse (n, n) ;
                C.class = op.optype ;

                % C<A,struct> = A op A.  The set union and intersection of A
                % and A are the same, so eWiseMult gives the same result.  It
                % is used for bshift, since the built-in bitshift function in
                % Octave requires a scalar shift.
                if (isequal (op.opname, 'bshift'))
                    C1 = GB_mex_Matrix_eWiseMult (C, A, [ ], op, A, A, desc) ;
                else
                    C1 = GB_spec_Matrix_eWiseAdd (C, A, [ ], op, A, A, desc) ;
                end
                C2 = GB_mex_ewise_alias8 (C, op, A, desc) ;
                GB_spec_compare (C1, C2) ;

                % alpha and beta are not used, so eWiseUnion is also the same
                C2 = GB_mex_ewise_alias8 (C, op, A, desc, 1, 2) ;
                GB_spec_compare (C1, C2) ;
            end
        end
    end
end

GB_mex_jit_control (save_jit) ;

fprintf ('test344: all tests passed\n') ;
