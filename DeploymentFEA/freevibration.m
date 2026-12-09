% This routine computes the natural frequencies of the system
%
% function n_freq = freevibration(K, M);
%
% INPUTS
% ------
% K - Reduced global stiffness matrix (n_dof x n_dof)
% M - Reduced global mass matrix (n_dof x n_dof)
%
% OUTPUT
% ------
% freq - The first 12 natural frequencies of the system (Hz) (12 x 1)
% 

function freq = freevibration(K, M);
    [V, D] = eigs(K, M, 12, 'smallestabs');

    lambda = diag(D);
    omega = sqrt(lambda);
    freq = omega / (2*pi);
end