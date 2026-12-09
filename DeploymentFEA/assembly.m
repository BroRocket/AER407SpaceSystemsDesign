% This routine computes the global stiffness and mass matrices
%
% function [K, M] = assembly(EI, EA, pA, X, Y, conn)
%
% INPUTS
% ------
% EI - Flexural rigidity of each element [Nm^2] (n_conn x 1)
% EA - Axial rigidity of each element [N] (n_conn x 1)
% pA - Mass per unit length of each element [kg/m] (n_conn x 1)
% X - X coordinates of the nodes [m] (n_nodes x 1)
% Y - Y coordinates of the nodes [m] (n_nodes x 1)
% conn - Element connectivity matrix (n_conn x 2)
%
% OUTPUT
% ------
% K - Global stiffness matrix (n_nodes * 3 x n_nodes * 3)
% M - Global mass matrix (n_nodes * 3 x n_nodes * 3)
% 

function [K, M] = assembly(EI, EA, pA, X, Y, conn)
    
    n_nodes = length(X);
    n_conn = length(conn);

    K = zeros(n_nodes * 3, n_nodes * 3); % Stiffness matrix
    M = zeros(n_nodes * 3, n_nodes * 3); % Mass matrix
    
    for i = 1:n_conn
        X1 = X(conn(i,1));
        Y1 = Y(conn(i,1));
        X2 = X(conn(i,2));
        Y2 = Y(conn(i,2));
        glob_i1 = conn(i,1) * 3 - 2;
        glob_i2 = conn(i,2) * 3 - 2;
        
        % Solve element K and M
        K_elem = ElementStiffMat(EA(i), EI(i), X1, Y1, X2, Y2);
        M_elem = ElementMassMat(pA(i), X1, Y1, X2, Y2);
        
        % Populate K
        K(glob_i1:glob_i1+2, glob_i1:glob_i1+2) = ...
            K(glob_i1:glob_i1+2, glob_i1:glob_i1+2) + K_elem(1:3, 1:3);

        K(glob_i1:glob_i1+2, glob_i2:glob_i2+2) = ...
            K(glob_i1:glob_i1+2, glob_i2:glob_i2+2) + K_elem(1:3, 4:6);

        K(glob_i2:glob_i2+2, glob_i1:glob_i1+2) = ...
            K(glob_i2:glob_i2+2, glob_i1:glob_i1+2) + K_elem(4:6, 1:3);

        K(glob_i2:glob_i2+2, glob_i2:glob_i2+2) = ...
            K(glob_i2:glob_i2+2, glob_i2:glob_i2+2) + K_elem(4:6, 4:6);
        
        % Populate M
        M(glob_i1:glob_i1+2, glob_i1:glob_i1+2) = ...
            M(glob_i1:glob_i1+2, glob_i1:glob_i1+2) + M_elem(1:3, 1:3);

        M(glob_i1:glob_i1+2, glob_i2:glob_i2+2) = ...
            M(glob_i1:glob_i1+2, glob_i2:glob_i2+2) + M_elem(1:3, 4:6);

        M(glob_i2:glob_i2+2, glob_i1:glob_i1+2) = ...
            M(glob_i2:glob_i2+2, glob_i1:glob_i1+2) + M_elem(4:6, 1:3);

        M(glob_i2:glob_i2+2, glob_i2:glob_i2+2) = ...
            M(glob_i2:glob_i2+2, glob_i2:glob_i2+2) + M_elem(4:6, 4:6);

    end
end