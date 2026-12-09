function tri = make_uxo_stl(stlFile, d, L, varargin)
%MAKE_UXO_STL  Parametric UXO surface of revolution -> STL (axis along +x, tail at x=0).
%   tri = make_uxo_stl('proj155.stl', 0.155, 0.70)                     % projectile
%   tri = make_uxo_stl('mortar81.stl', 0.081, 0.50, 'fins', 6)          % mortar with 6 fins
% Profile: flat base -> boattail -> cylinder (with rotating band) -> tangent ogive nose.
% Edge length ~ lambda/10 at 4.6 GHz by default. Approximate shapes: CHECK proportions.
p = inputParser;
p.addParameter('edge', 0.0065);
p.addParameter('noseFrac', 0.35);     % ogive length / L
p.addParameter('tailFrac', 0.08);     % boattail length / L
p.addParameter('baseFrac', 0.85);     % base diameter / d
p.addParameter('band', true);         % copper rotating band near the tail
p.addParameter('fins', 0);            % number of tail fins (mortars, rockets)
p.parse(varargin{:}); o = p.Results;
r = d/2; Ln = o.noseFrac*L; Lt = o.tailFrac*L; Lc = L - Ln - Lt; rb = o.baseFrac*r;
% --- axial profile r(x) ---
ns = max(8, ceil(L/o.edge));
x = linspace(0, L, ns);
rx = zeros(size(x));
for i = 1:ns
    xi = x(i);
    if xi < Lt
        rx(i) = rb + (r - rb)*xi/Lt;                                  % boattail
    elseif xi <= Lt + Lc
        rx(i) = r;                                                    % body
        if o.band && xi > Lt + 0.05*L && xi < Lt + 0.08*L, rx(i) = 1.03*r; end
    else
        s = xi - (Lt + Lc); R = (r^2 + Ln^2)/(2*r);                   % tangent ogive radius
        rx(i) = max(sqrt(max(R^2 - (Ln - s)^2, 0)) - (R - r), 1e-4);
    end
end
na = max(12, ceil(2*pi*r/o.edge));
th = linspace(0, 2*pi, na+1); th(end) = [];
[TH, XX] = meshgrid(th, x); RR = repmat(rx(:), 1, na);
V = [XX(:), RR(:).*cos(TH(:)), RR(:).*sin(TH(:))];
id = reshape(1:numel(XX), ns, na);
F = [];
for j = 1:na
    j2 = mod(j, na) + 1;
    for i = 1:ns-1
        F(end+1,:) = [id(i,j) id(i+1,j) id(i+1,j2)]; %#ok<AGROW>
        F(end+1,:) = [id(i,j) id(i+1,j2) id(i,j2)];  %#ok<AGROW>
    end
end
% end caps: flat base disk at x=0, closed nose tip
c0 = size(V,1) + 1; V(end+1,:) = [0 0 0];
c1 = size(V,1) + 1; V(end+1,:) = [L 0 0];
for j = 1:na
    j2 = mod(j, na) + 1;
    F(end+1,:) = [c0 id(1,j2) id(1,j)];   %#ok<AGROW>
    F(end+1,:) = [c1 id(ns,j) id(ns,j2)]; %#ok<AGROW>
end
% thin rectangular tail fins (two triangles per side), span 1.2 r beyond the body
for k = 1:o.fins
    a = 2*pi*(k-1)/o.fins; e = [0 cos(a) sin(a)];
    chord = 0.12*L; p1 = [0 0 0] + r*e; p2 = p1 + [chord 0 0]; p3 = p2 + 1.2*r*e; p4 = p1 + 1.2*r*e;
    b = size(V,1); V = [V; p1; p2; p3; p4]; %#ok<AGROW>
    F = [F; b+[1 2 3]; b+[1 3 4]; b+[1 3 2]; b+[1 4 3]]; %#ok<AGROW>
end
tri = triangulation(F, V);
if ~isempty(stlFile), stlwrite(tri, stlFile); end
end
