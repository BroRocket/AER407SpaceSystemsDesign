% This routine computes frequency response using the full order dynamic
% stiffness matrix
%
% freq_response = frfanalysis(K, M, C, f, omega);
%
% INPUTS
% ------
% K - Reduced global stiffness matrix (n_dof x n_dof)
% M - Reduced global mass matrix (n_dof x n_dof)
% C - Reduced global damping matrix (n_dof x n_dof)
% f - Harmonic excitation force amplitude vector (n_dof x 1)
% omega - Angular excitation frequency [rad/s]
% 
% OUTPUT
% ------
% freq_response - Complex displacement amplitude vector (n_dof x 1)
% 

function freq_response = frfanalysis(K, M, C, f, omega);

    A = K + 1j * omega * C - omega^2 * M;

    freq_response = A \ f;

end