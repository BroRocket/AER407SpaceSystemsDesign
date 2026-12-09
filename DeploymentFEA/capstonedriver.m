% capstonedriver.m
% Static displacement and free vibration of RTG frame.
% Requires Mesh.m and freevibration functions.
clear; clc; close all;

% Load mesh (change filename to analyze another compatible mesh)
mesh_file = 'MeshRTGhor.m';
run(mesh_file);

% Assemble global stiffness and consistent structural mass matrices
[K,M] = assembly(EI,EA,pA,X,Y,NOD);

% Represent RTG as two equal translational lumped masses.
% Neglect RTG rotary inertia and rigid coupling between attachment nodes.
load_nodes = [9,10];
for n = load_nodes
    idx = [3*n-2,3*n-1];
    M(idx,idx) = M(idx,idx) + (m_RTG/2)*eye(2);
end

% Apply fixed boundary conditions
K_active = K(dof_active,dof_active);
M_active = M(dof_active,dof_active);

% Natural frequencies [Hz] (first 12, per AER501 function)
freq = sort(freevibration(K_active,M_active));
fprintf('Natural frequencies [Hz]:\n');
disp(freq(:));

% Static displacement under mesh-defined RTG point loads
% Truss self-weight is not included in f.
u = zeros(3*numel(X),1);
u(dof_active) = K_active\f(dof_active);
ux = u(1:3:end);
uy = u(2:3:end);
theta = u(3:3:end);
u_mag = hypot(ux,uy);

fprintf('Node 9 vertical displacement: %.6f mm\n',uy(9)*1e3);
fprintf('Node 10 vertical displacement: %.6f mm\n',uy(10)*1e3);
fprintf('Maximum displacement magnitude: %.6f mm\n',max(u_mag)*1e3);

% Plot original and deformed mesh (automatic visual scaling)
scale = 1;
% if max(u_mag)>0
%     scale = 0.1*(max(X)-min(X))/max(u_mag);
% end
Xd = X(:)+scale*ux;
Yd = Y(:)+scale*uy;
figure; hold on; grid on; axis equal;
for e = 1:size(NOD,1)
    nodes = NOD(e,:);
    h1 = plot(X(nodes),Y(nodes),'k--');
    h2 = plot(Xd(nodes),Yd(nodes),'b-');
end
xlabel('x [m]'); ylabel('y [m]');
legend([h1,h2],{'Undeformed','Deformed'},'Location','best');
title(sprintf('RTG truss static deformation (scale = %.3g)',scale));
