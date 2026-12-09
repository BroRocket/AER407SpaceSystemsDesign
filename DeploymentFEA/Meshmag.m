% Meshmag.m
% CFRP cantilever boom: 30 nodes, 29 beam elements.
L = 3;
X = linspace(0,L,30);
Y = zeros(size(X));
NOD = [(1:29)',(2:30)'];
constr_node = 1;
dof_restr = 1:3;
dof_active = 4:3*numel(X);

% CFRP effective properties (assumed; replace with measured values)
E = 140e9; rho = 1600;
b = 0.020; h = 0.020; d = 0.008;
A = b*h-pi*d^2/4;
I = b*h^3/12-pi*d^4/64;
EI = E*I * ones(length(NOD),1);
EA = E*A * ones(length(NOD),1);
pA = rho*A * ones(length(NOD),1);

% Magnetometer tip mass and equivalent 1g point load
m_mag = 0.5;
m_RTG = m_mag; % Compatibility with existing capstonedriver.m
accel = 9.81;
F = m_mag*accel;
load_nodes = 30;
f = zeros(3*numel(X),1);
f(3*load_nodes-1) = -F;
f_active = f(dof_active);
