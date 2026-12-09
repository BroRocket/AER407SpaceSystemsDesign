% MeshRTGhor.m
% Single cantilever beam, 12 nodes and 11 elements.
L1 = 0.100; L2 = 0.285; L3 = 0.285; L4 = 0.100;
L = L1+L2+L3+L4;
X = linspace(0,L,12);
Y = zeros(size(X));
NOD = [(1:11)',(2:12)'];
constr_node = 1;
dof_restr = 1:3;
dof_active = 4:3*numel(X);

% Aluminum 6061-T6, SI units
E = 69e9; rho = 2700;
b = 0.035; h = 0.010;
A = b*h;
I_weak = b*h^3/12;
I_strong = h*b^3/12;
EI_weak = E*I_weak;
EI_strong = E*I_strong;
EI = EI_strong * ones(length(NOD),1); % Change to EI_strong if appropriate
EA = E*A * ones(length(NOD),1);
pA = rho*A * ones(length(NOD),1);

% RTG tip mass and equivalent 1g point load
m_RTG = 47.25;
accel = 9.81;
F = m_RTG*accel;
load_nodes = 12;
f = zeros(3*numel(X),1);
f(3*load_nodes-1) = -F;
f_active = f(dof_active);
