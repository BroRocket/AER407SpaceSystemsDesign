% MeshRTGVert.m
% RTG vertical-plane frame: four nodes (three elements) per member.
%  2   4       6       8   10
%  o---o-------o-------o---o
%  |   |\     /|\     /|   |
%  |   |  X    |  X    |   |
%  |   |/     \|/     \|   |
%  o---o-------o-------o---o
%  1   3       5       7   9
% Diagonal crossings assumed unconnected.

% Geometry (m)
L1 = 0.100; L2 = 0.285; L3 = 0.285; L4 = 0.100;
H = 0.230;
x = [0,L1,L1+L2,L1+L2+L3,L1+L2+L3+L4];
X = repelem(x,2);
Y = repmat([0,H],1,5);

% Original member connectivity
members = [1,3; 3,5; 5,7; 7,9;
           2,4; 4,6; 6,8; 8,10;
           1,2; 3,4; 5,6; 7,8; 9,10;
           3,6; 4,5; 5,8; 6,7];

% Refine each member into three elements (four nodes).
% Preserve original joint numbering; append two interior nodes per member.
NOD = zeros(3*size(members,1),2);
for e = 1:size(members,1)
    i = members(e,1); j = members(e,2);
    k = numel(X)+1;
    X(k:k+1) = X(i)+(X(j)-X(i))*[1/3,2/3];
    Y(k:k+1) = Y(i)+(Y(j)-Y(i))*[1/3,2/3];
    NOD(3*e-2:3*e,:) = [i,k; k,k+1; k+1,j];
end

% Constrained nodes and DOFs (ux, uy, theta per node)
constr_node = [1,2];
dof_restr = 1:6;
dof_active = 7:3*numel(X);

% Aluminum 6061-T6 (nominal properties, SI units)
E = 69e9;
rho = 2700;
b = 0.035; h = 0.010; % assumed out-of-plane width and in-plane depth
A = b*h;
I_weak = b*h^3/12;
I_strong = h*b^3/12;
EI_weak = E*I_weak;
EI_strong = E*I_strong;
EI = EI_weak * ones(length(NOD),1); % change to EI_strong if 35 mm is in-plane
EA = E*A * ones(length(NOD),1);
pA = rho*A * ones(length(NOD),1);

% Equal downward point loads at original nodes 9 and 10
m_RTG = 47.25; % kg, assumed total mass represented by this plane
accel = 9.81; % m/s^2, equivalent static load case
F = m_RTG*accel;
f = zeros(3*numel(X),1);
f([26,29]) = -F/2;
f_active = f(dof_active);

% Static analysis using existing AER501 assembly function:
% [K,M] = assembly(EI,EA,pA,X,Y,NOD);
% u = zeros(3*numel(X),1);
% u(dof_active) = K(dof_active,dof_active)\f_active;
% For vibration analysis, include RTG mass/inertia in M separately.
