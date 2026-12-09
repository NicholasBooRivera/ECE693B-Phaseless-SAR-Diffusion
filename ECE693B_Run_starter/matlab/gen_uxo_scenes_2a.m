function [X, L] = gen_uxo_scenes_2a(outdir, varargin)
% GEN_UXO_SCENES_2A  gen_uxo_scenes plus a second, 90-degree view of every scene (multi-aspect).
%   'twoView', true also returns L.scatW{i}: the SAME physical scene (same random draws) rendered as
%   seen from a second rail whose centre sits at (+sceneW/2, sceneY0+sceneW/2) in this scene's
%   coordinates and which runs along +y, looking -x: Nick's 2-pass setup (pass 1 looks N and moves E,
%   pass 2 looks W and moves N, both 10 ft from the scene centre). View-dependent terms are recomputed
%   for that rail (incidence angle and ground bounce, UXO aspect-dependent RCS, shadows); ground
%   speckle gets an independent draw (a rough surface decorrelates over 90 deg of aspect).
%   Positions in L.scatW are still in the FIRST view's coordinates.
%GEN_UXO_SCENES  Tier-1 ground-truth reflectivity scenes for the UXO diffusion prior.
%
%   gen_uxo_scenes('data_uxo')                                % one shard of 5000 scenes
%   gen_uxo_scenes('data_uxo','nScenes',5000,'shard',3)             % shard 3 (seed = baseSeed + shard)
%   [X,L] = gen_uxo_scenes('', 'nScenes',16,'write',false);         % in memory, for previews
%
% Each scene is a 64x64 COMPLEX reflectivity map (units: sqrt(m^2) per pixel) of a
% 20 ft x 20 ft patch of ground in front of a linear rail. It contains
%   - bare-soil clutter from the Oh (1992) model, HH, at each pixel's local incidence angle,
%     with spatially varying moisture/roughness, large-scale topography, speckle and texture
%   - vegetation patches, rocks and metal fragments (false-alarm clutter)
%   - 0-4 surface-laid UXO: near-field physical-optics cylinder body, base disk / fins, nose,
%     ground bounce (four-path model), and radar shadow behind the target
% Antenna patterns, 1/R^2 spreading, noise and platform errors are NOT in the images:
% they belong to the forward model used to make test datacubes.
%
% Output per shard (HDF5, read with h5py; MATLAB column-major -> transpose axes in Python):
%   /X_re, /X_im   [n n N] single   complex reflectivity, rows = ground range, cols = cross-range
%   /scene         [nSceneParams N] single   per-scene parameters (names in /scene_names attr)
%   /targets       [maxT 9 N] single         per-target labels (names in /target_names attr)
%   params.mat     every generator setting, plus the UXO library
%
% Tier-1 modelling choices that are heuristic (to be replaced by CAD RCS tables in Tier 2)
% are marked HEURISTIC in the code.

p = inputParser;
% ---- geometry (P452 + H-1498 rail setup) ----
p.addParameter('n', 64);                  % pixels per side
p.addParameter('sceneW', 20*0.3048);      % scene side [m] (20 ft)
p.addParameter('sceneY0', 0.0);           % ground range of the near edge [m] (0 = directly below the rail)
p.addParameter('height', 5.25*0.3048);    % antenna height above the scene ground [m]: 5 ft rail + 0-0.5 ft raise
p.addParameter('heightJitter', 0.25*0.3048); % +/- per scene [m]  -> 5.0 .. 5.5 ft
p.addParameter('railLen', 1.2);           % rail length [m], centred on the scene's cross-range centre
p.addParameter('fBand', [4.0e9 4.6e9]);   % P452 band [Hz]
p.addParameter('nApSamples', 9);          % rail samples used to average aspect-dependent scattering
% ---- ground ----
p.addParameter('mvRange', [0.05 0.35]);   % volumetric moisture (m^3/m^3)
p.addParameter('sRange', [0.003 0.03]);   % RMS height [m]
p.addParameter('fieldVar', 0.2);          % +/- fractional spatial variation of mv and s
p.addParameter('fieldCorr', [0.5 2.0]);   % correlation length of mv/s variation [m]
p.addParameter('slopeMaxDeg', 5);         % planar ground slope, each axis
p.addParameter('topoAmp', [0 0.10]);      % RMS of large-scale undulation [m]
p.addParameter('topoCorr', [1 3]);        % its correlation length [m]
p.addParameter('textureNu', [2 40]);      % gamma texture shape (small = spiky clutter)
p.addParameter('clutterScaleDb', [-15 8]); % per-scene gain on Oh-model clutter. v3: lowered from [-5 18] so ~2/3 of targets have SCR > 0 dB
                                          % (median 5 dB); the 11/08 on-ground scan's image statistics stay inside the simulated range
p.addParameter('nVeg', [0 3]);            % vegetation patches
p.addParameter('vegBoostDb', [1.5 6]);
% ---- clutter objects ----
p.addParameter('nRocks', [0 10]);
p.addParameter('rockDiam', [0.02 0.15]);
p.addParameter('nFrags', [0 5]);
p.addParameter('fragDiam', [0.01 0.05]);
p.addParameter('pTree', 0.4);             % probability of 1-2 trees in or near the scene
p.addParameter('treeSigmaDb', [-5 8]);    % trunk-ground dihedral RCS [dBsm]  -- HEURISTIC
p.addParameter('treeMargin', 3.0);        % trees may stand up to this far outside the scene [m]
% ---- targets ----
p.addParameter('maxT', 4);
p.addParameter('pEmpty', 0.15);
p.addParameter('countWeights', [0.35 0.30 0.20 0.15]);   % P(1..4 targets | not empty)
p.addParameter('minSep', 0.5);            % minimum distance between UXO centres [m]
p.addParameter('pTilt', 0.3);             % probability a UXO rests tilted
p.addParameter('tiltMaxDeg', 15);
p.addParameter('scaleRange', [0.85 1.15]);
p.addParameter('condRange', [0.5 1.0]);   % reflectivity factor (corrosion / paint)
p.addParameter('typeWeights', [1 1 1 1 1 1 3]);   % last = the lab's 4.5 in x 12 in steel pipe surrogate
p.addParameter('pLift', 0.1);             % probability a target sits on a support (e.g. bucket)
p.addParameter('liftRange', [0.25 0.40]); % support height [m]
% ---- run ----
p.addParameter('nScenes', 5000);
p.addParameter('shard', 1);
p.addParameter('baseSeed', 1000);
p.addParameter('write', true);
p.addParameter('returnScatterers', false);   % also return exact 3-D scatterer lists (for raw-data simulation)
p.addParameter('twoView', false);            % also render the second (90 deg) view: L.scatW
p.parse(varargin{:}); P = p.Results;

UXO = uxo_library();
rng(P.baseSeed + P.shard, 'twister');

n = P.n; dx = P.sceneW / n;
xs = -P.sceneW/2 + dx/2 + (0:n-1)*dx;              % cross-range pixel centres
ys = P.sceneY0 + dx/2 + (0:n-1)*dx;                % ground-range pixel centres
[Xg, Yg] = meshgrid(xs, ys);                       % rows = range, cols = cross-range
fc = mean(P.fBand); c0 = 299792458; lam = c0/fc; k = 2*pi/lam;
G = struct('n',n,'dx',dx,'xs',xs,'ys',ys,'Xg',Xg,'Yg',Yg,'k',k,'lam',lam, ...
           'ua', linspace(-P.railLen/2, P.railLen/2, P.nApSamples), 'rc', [0 0], 'rdir', [1 0]);
G2 = G; G2.rc = [P.sceneW/2, P.sceneY0 + P.sceneW/2]; G2.rdir = [0 1];   % second rail (looks -x, moves +y)

sceneNames  = {'mv','s_rms','ks','height','slope_x_deg','slope_y_deg','topo_rms', ...
               'tex_nu','n_veg','n_rocks','n_frags','n_targets','clutter_scale_db','n_trees'};
targetNames = {'present','type','x','y','yaw_deg','tilt_deg','diam','length','cond','lift'};
X = complex(zeros(n, n, P.nScenes, 'single'));
L.scene = zeros(numel(sceneNames), P.nScenes, 'single');
L.targets = zeros(P.maxT, numel(targetNames), P.nScenes, 'single');

for i = 1:P.nScenes
    S = sample_scene(P, G, UXO);
    if P.twoView, st0 = rng; end
    [x, S1, SC] = render_scene(S, P, G, UXO);
    X(:,:,i) = single(x);
    if P.returnScatterers, L.scat{i} = SC; end
    if P.twoView
        st1 = rng; rng(st0);                                   % replay the same random draws
        [~, ~, SCW] = render_scene(S, P, G2, UXO);
        rng(st1);
        rs = RandStream('mt19937ar', 'Seed', mod(P.baseSeed*7919 + P.shard*104729 + i, 2^31));
        ic = SCW.src == 0;                                     % ground clutter: new speckle for this aspect
        SCW.amp(ic) = abs(SCW.amp(ic)) .* (randn(rs, nnz(ic), 1) + 1j*randn(rs, nnz(ic), 1)) / sqrt(2);
        L.scatW{i} = SCW;
    end
    S = S1;
    L.scene(:,i) = [S.mv S.s S.k*S.s S.h S.slx S.sly S.topoRms S.nu S.nVeg S.nRocks S.nFrags S.nT S.cs numel(S.trees)];
    for t = 1:S.nT
        T = S.T(t);
        L.targets(t,:,i) = [1 T.type T.x T.y rad2deg(T.yaw) rad2deg(T.tilt) T.d T.L T.cond T.lift];
    end
end
L.sceneNames = sceneNames; L.targetNames = targetNames; L.uxo = UXO; L.grid = G;

if ~P.write, return; end
if ~exist(outdir, 'dir'), mkdir(outdir); end
f = fullfile(outdir, sprintf('uxo_scenes_shard%03d.h5', P.shard));
if isfile(f), delete(f); end
h5create(f, '/X_re', size(X), 'Datatype', 'single', 'ChunkSize', [n n 64], 'Deflate', 4);
h5create(f, '/X_im', size(X), 'Datatype', 'single', 'ChunkSize', [n n 64], 'Deflate', 4);
h5write(f, '/X_re', real(X)); h5write(f, '/X_im', imag(X));
h5create(f, '/scene', size(L.scene), 'Datatype', 'single'); h5write(f, '/scene', L.scene);
h5create(f, '/targets', size(L.targets), 'Datatype', 'single'); h5write(f, '/targets', L.targets);
h5writeatt(f, '/scene', 'names', strjoin(sceneNames, ','));
h5writeatt(f, '/targets', 'names', strjoin(targetNames, ','));
h5writeatt(f, '/', 'pixel_m', dx); h5writeatt(f, '/', 'xs', xs); h5writeatt(f, '/', 'ys', ys);
h5writeatt(f, '/', 'uxo_types', strjoin({UXO.name}, ','));
save(fullfile(outdir, sprintf('params_shard%03d.mat', P.shard)), 'P', 'UXO', 'sceneNames', 'targetNames');
fprintf('Wrote %s (%d scenes)\n', f, P.nScenes);
end

% =====================================================================================
function UXO = uxo_library()
% Approximate outer dimensions [m]. CHECK against your own UXO references before relying on them.
UXO = struct( ...
 'name',   {'grenade_40mm','mortar_60mm','mortar_81mm','projectile_105mm','projectile_155mm','rocket_2.75in','pipe_4.5in_x_12in'}, ...
 'd',      {0.040,          0.060,        0.081,        0.105,             0.155,             0.070,          0.1143}, ...
 'L',      {0.10,           0.30,         0.50,         0.50,              0.70,              1.00,           0.3048}, ...
 'fins',   {false,          true,         true,         false,             false,             true,           false}, ...
 'open',   {false,          false,        false,        false,             false,             false,          true});
end

% =====================================================================================
function S = sample_scene(P, G, UXO)
u = @(r) r(1) + (r(2)-r(1))*rand;
S.k = G.k;
S.h = P.height + P.heightJitter*(2*rand-1);
S.mv = u(P.mvRange);  S.s = u(P.sRange);
S.fieldCorr = u(P.fieldCorr);
S.slx = P.slopeMaxDeg*(2*rand-1); S.sly = P.slopeMaxDeg*(2*rand-1);
S.topoRms = u(P.topoAmp); S.topoCorr = u(P.topoCorr);
S.nu = u(P.textureNu);
S.nVeg = randi(P.nVeg); S.nRocks = randi(P.nRocks); S.nFrags = randi(P.nFrags);
S.cs = u(P.clutterScaleDb);
S.trees = zeros(0,4);                                   % [x y trunk_radius sigma_m2]
if rand < P.pTree
    for j = 1:randi([1 2])
        S.trees(end+1,:) = [G.xs(1) - P.treeMargin + (G.xs(end)-G.xs(1) + 2*P.treeMargin)*rand, ...
                            G.ys(1) + 1.0 + (G.ys(end) - G.ys(1) + P.treeMargin - 1.0)*rand, ...
                            0.05 + 0.20*rand, 10^(u(P.treeSigmaDb)/10)];
    end
end
% targets
if rand < P.pEmpty
    S.nT = 0;
else
    w = cumsum(P.countWeights)/sum(P.countWeights); S.nT = find(rand <= w, 1);
end
tw = cumsum(P.typeWeights)/sum(P.typeWeights);
margin = 0.4; T = struct('type',{},'x',{},'y',{},'yaw',{},'tilt',{},'d',{},'L',{},'cond',{},'fins',{},'open',{},'lift',{});
tries = 0;
while numel(T) < S.nT && tries < 200
    tries = tries + 1;
    x = G.xs(1) + margin + (G.xs(end) - G.xs(1) - 2*margin)*rand;
    y = G.ys(1) + margin + (G.ys(end) - G.ys(1) - 2*margin)*rand;
    if ~isempty(T) && min(hypot([T.x]-x, [T.y]-y)) < P.minSep, continue; end
    ty = find(rand <= tw, 1); sc = u(P.scaleRange);
    tilt = 0; if rand < P.pTilt, tilt = deg2rad(P.tiltMaxDeg*rand); end
    lift = 0; if rand < P.pLift, lift = u(P.liftRange); tilt = 0; end
    if UXO(ty).open, sc = 1; end                      % the lab pipe has known dimensions
    T(end+1) = struct('type',ty,'x',x,'y',y,'yaw',pi*rand,'tilt',tilt, ...   %#ok<AGROW>
        'd',UXO(ty).d*sc,'L',UXO(ty).L*sc,'cond',u(P.condRange),'fins',UXO(ty).fins, ...
        'open',UXO(ty).open,'lift',lift);
end
S.T = T; S.nT = numel(T);
end

% =====================================================================================
function [x, S, SC] = render_scene(S, P, G, UXO) %#ok<INUSD>
n = G.n; k = G.k; X = G.Xg; Y = G.Yg;
% ---------- ground fields ----------
cpx = S.fieldCorr / G.dx;
mv = S.mv * (1 + P.fieldVar * clip1(smooth_field(n, cpx)));
sr = S.s  * (1 + P.fieldVar * clip1(smooth_field(n, cpx)));
er = topp_eps(mv);
z  = tand(S.slx)*X + tand(S.sly)*(Y - mean(G.ys)) + S.topoRms*smooth_field(n, S.topoCorr/G.dx);
[zx, zy] = gradient(z, G.dx);
nrm = cat(3, -zx, -zy, ones(n));  nrm = nrm ./ vecnorm(nrm, 2, 3);
% line of sight from the rail centre (incidence angle seen by the aperture centre)
v = cat(3, X - G.rc(1), Y - G.rc(2), z - S.h); R = vecnorm(v, 2, 3); v = v ./ R;
cosI = -sum(v .* nrm, 3);                                    % cos(local incidence)
thI = acos(min(max(cosI, cosd(85)), cosd(10)));              % Oh model fitted ~10-70 deg; clamp
ks = min(max(k*sr, 0.1), 6);
sig0 = oh_hh(thI, er, ks);
% vegetation patches (stronger, spikier volume clutter) -- HEURISTIC
veg = zeros(n);
for j = 1:S.nVeg
    c = [G.xs(randi(n)) G.ys(randi(n))]; r = 0.3 + 0.9*rand;
    veg = max(veg, exp(-((X-c(1)).^2 + (Y-c(2)).^2)/(2*r^2)));
end
sig0 = sig0 .* 10.^(veg * (P.vegBoostDb(1) + diff(P.vegBoostDb)*rand) / 10) * 10^(S.cs/10);
nuMap = S.nu ./ (1 + 3*veg);                                  % vegetation -> spikier texture
tex = randg(repmat(nuMap, 1, 1)) ./ nuMap;                    % gamma texture, mean 1
amp = sqrt(sig0 * G.dx^2 .* tex);
spk = (randn(n) + 1j*randn(n)) / sqrt(2);                     % fully developed speckle
% ---------- radar shadows of the UXO ----------
shadow = ones(n);
for t = 1:S.nT, shadow = shadow .* (1 - (1-0.05) * shadow_frac(S.T(t), S.h, G)); end
x = amp .* spk .* shadow;
% exact scatterer list: one clutter scatterer per pixel, jittered inside its cell (no lattice artefacts)
SC.pos = [X(:) + (rand(n*n,1)-0.5)*G.dx, Y(:) + (rand(n*n,1)-0.5)*G.dx, z(:)];
SC.amp = x(:);
SC.src = zeros(n*n,1);        % scatterer origin: 0 clutter, 1 rock, 2 fragment, 5 tree, 10+t = UXO number t
% ---------- clutter objects ----------
G.ground = struct('er', er, 's', sr, 'thI', thI);
SC.curSrc = 1;
for j = 1:S.nRocks                     % dielectric rocks: optical-region sphere, |Gamma0|^2 * pi a^2
    a = (P.rockDiam(1) + diff(P.rockDiam)*rand)/2; e = 4 + 4*rand;
    G0 = abs((1-sqrt(e))/(1+sqrt(e)))^2;
    [x, SC] = add_point(x, SC, G, [G.xs(randi(n)) G.ys(randi(n)) a], sqrt(G0*pi*a^2), S.h);
end
SC.curSrc = 2;
for j = 1:S.nFrags                     % metal fragments: sphere-equivalent with random shape glint
    a = (P.fragDiam(1) + diff(P.fragDiam)*rand)/2; g = 10^((10*rand-5)/10);
    [x, SC] = add_point(x, SC, G, [G.xs(randi(n)) G.ys(randi(n)) a], sqrt(g*pi*a^2), S.h);
end
% ---------- UXO ----------
for t = 1:S.nT, SC.curSrc = 10 + t; [x, SC] = add_uxo(x, SC, S.T(t), G, S.h); end
% ---------- trees (may stand outside the image; they still enter the raw-data simulation) ----------
for j = 1:size(S.trees,1)
    tr = S.trees(j,:); ph = 2*pi*rand;
    % strong trunk-ground dihedral at the base + weaker returns up the trunk (layover in the image)
    zs = [0 0.4 0.8 1.2 1.6 2.0]; wz = [1 0.25 0.2 0.15 0.12 0.1];
    for q = 1:numel(zs)
        A = sqrt(tr(4)) * wz(q);
        SC.pos(end+1,:) = [tr(1) tr(2) zs(q)]; SC.amp(end+1,1) = A*exp(1j*(ph + 2*pi*rand)); SC.src(end+1,1) = 5;
    end
    x = splat_only(x, G, [tr(1) tr(2)], sqrt(tr(4)));
end
end

function x = splat_only(x, G, p, A)
fi = (p(2) - G.ys(1))/G.dx + 1; fj = (p(1) - G.xs(1))/G.dx + 1;
i0 = floor(fi); j0 = floor(fj);
if i0 < 1 || j0 < 1 || i0 >= G.n || j0 >= G.n, return; end
v = A*exp(2j*pi*rand); a = fi - i0; b = fj - j0;
x(i0,j0) = x(i0,j0) + (1-a)*(1-b)*v;  x(i0+1,j0) = x(i0+1,j0) + a*(1-b)*v;
x(i0,j0+1) = x(i0,j0+1) + (1-a)*b*v;  x(i0+1,j0+1) = x(i0+1,j0+1) + a*b*v;
end

% =====================================================================================
function [x, SC] = add_uxo(x, SC, T, G, h)
k = G.k; lam = G.lam; a = T.d/2;
w = [cos(T.yaw)*cos(T.tilt), sin(T.yaw)*cos(T.tilt), sin(T.tilt)];     % axis (tail -> nose)
c = [T.x, T.y, T.lift + a + T.L/2*sin(T.tilt)];                         % body centre
ph0 = 2*pi*rand;                                                        % unknown micro-geometry phase
% --- body: near-field PO of a cylinder, coherent sum of axial strips over each rail sample ---
Ns = max(5, ceil(T.L/0.01)); s = linspace(-T.L/2, T.L/2, Ns); ds = T.L/(Ns-1);
pj = c + s.'*w;                                                         % Ns x 3
Ap = [G.rc(1) + G.ua(:)*G.rdir(1), G.rc(2) + G.ua(:)*G.rdir(2), h*ones(numel(G.ua),1)];   % rail samples
sig = zeros(numel(G.ua),1); lit = zeros(Ns,1);
for i = 1:numel(G.ua)
    d = pj - Ap(i,:); Rj = vecnorm(d, 2, 2); l = d ./ Rj;
    sinb = abs(l*w.'); cosb = sqrt(1 - sinb.^2);
    % polarisation (HH: E horizontal, perpendicular to the horizontal LOS)  -- HEURISTIC for small ka
    lh = l(:,1:2) ./ vecnorm(l(:,1:2),2,2); e = [-lh(:,2) lh(:,1)];
    cphi = abs(e * w(1:2).' / max(norm(w(1:2)),1e-9));
    pol = cphi.^2 + min(1, (k*a)^2/4) * (1 - cphi.^2);
    E = sqrt(k*a) * sum(ds * sqrt(pol) .* cosb .* exp(-2j*k*Rj));
    sig(i) = abs(E)^2;
    % where along the body the specular (stationary-phase) point sits for this rail sample
    bw = sqrt(lam ./ (2*Rj));
    lit = max(lit, exp(-(asin(sinb)./bw).^2));
end
sigBody = mean(sig);                                                    % aperture-averaged RCS
wts = lit.^2; if sum(wts) < 1e-6, wts = ones(Ns,1); end
wts = wts / sum(wts);
for j = 1:Ns
    if wts(j) < 1e-4, continue; end
    [x, SC] = add_point(x, SC, G, pj(j,:), sqrt(T.cond*sigBody*wts(j)), h, ph0);
end
% --- tail: flat base disk (projectiles) or fin assembly (mortars, rockets) ---
pb = c - w*T.L/2; dir = Ap - pb; dir = dir ./ vecnorm(dir,2,2);
cosA = dir * (-w).';                                                    % base normal = -w
if T.open
    sigTail = 0.05*pi*a^2 * 10^((6*rand-3)/10);                         % open pipe end: rim only (HEURISTIC)
elseif T.fins
    sigTail = 0.5*pi*a^2 * 10^((6*rand-3)/10);                          % HEURISTIC fin return
else
    sA = sqrt(max(0, 1 - cosA.^2)); xx = 2*k*a*sA + 1e-9;
    sd = (4*pi^3*a^4/lam^2) * (2*besselj(1,xx)./xx).^2 .* cosA.^2 .* (cosA > 0);
    sigTail = mean(sd) + 0.05*pi*a^2;                                   % + rim diffraction floor (HEURISTIC)
end
[x, SC] = add_point(x, SC, G, pb, sqrt(T.cond*sigTail), h, ph0 + 2*pi*rand);
% --- nose (ogive tip): weak --- HEURISTIC
noseS = 0.02*pi*a^2; if T.open, noseS = 0.05*pi*a^2; end                % open pipe: second rim
[x, SC] = add_point(x, SC, G, c + w*T.L/2, sqrt(T.cond*noseS), h, ph0 + 2*pi*rand);
end

% =====================================================================================
function [x, SC] = add_point(x, SC, G, p, A, h, ph)
% Deposit a point scatterer at p = [x y z] with amplitude A [sqrt(m^2)], including
% (1) four-path ground bounce and (2) the sub-pixel two-way path phase, bilinearly splatted.
if nargin < 7, ph = 2*pi*rand; end
fi = (p(2) - G.ys(1))/G.dx + 1; fj = (p(1) - G.xs(1))/G.dx + 1;
i0 = floor(fi); j0 = floor(fj);
if i0 < 1 || j0 < 1 || i0 >= G.n || j0 >= G.n, return; end
ii = min(max(round(fi),1),G.n); jj = min(max(round(fj),1),G.n);
er = G.ground.er(ii,jj); sr = G.ground.s(ii,jj); th = G.ground.thI(ii,jj);
ct = cos(th); st = sin(th); q = sqrt(er - st^2);
rh = (ct - q)/(ct + q) * exp(-2*(G.k*sr*ct)^2);                        % Fresnel HH x Ament roughness loss
M = (1 + rh*exp(-2j*G.k*p(3)*ct))^2;                                    % four-path (direct + 2 single + double bounce)
R0 = [G.rc(1) G.rc(2) h];
Rp = norm(p - R0); Rc = norm([G.xs(jj) G.ys(ii) 0] - R0);
v = A * M * exp(1j*(ph - 2*G.k*(Rp - Rc)));
SC.pos(end+1,:) = p; SC.amp(end+1,1) = A * M * exp(1j*ph);    % intrinsic amplitude; path phase added by the simulator
SC.src(end+1,1) = SC.curSrc;
a = fi - i0; b = fj - j0;
x(i0,j0)     = x(i0,j0)     + (1-a)*(1-b)*v;
x(i0+1,j0)   = x(i0+1,j0)   + a*(1-b)*v;
x(i0,j0+1)   = x(i0,j0+1)   + (1-a)*b*v;
x(i0+1,j0+1) = x(i0+1,j0+1) + a*b*v;
end

% =====================================================================================
function f = shadow_frac(T, h, G)
% Fraction of the rail (3 samples) from which each ground pixel is hidden behind the UXO body.
a = T.d/2; w2 = [cos(T.yaw) sin(T.yaw)];
pA = [T.x T.y] - w2*T.L/2*cos(T.tilt); pB = [T.x T.y] + w2*T.L/2*cos(T.tilt);
htop = T.lift + 2*a + T.L*sin(T.tilt); hbot = T.lift;
us = [G.ua(1) 0 G.ua(end)]; f = zeros(G.n);
rc = [0 0]; rd = [1 0]; if isfield(G, 'rc'), rc = G.rc; rd = G.rdir; end
X = G.Xg(:); Y = G.Yg(:);
tq = linspace(max(0, 1 - htop/h), 1, 12);
for u = us
    hid = false(numel(X),1);
    for t = tq
        rx = rc(1) + u*rd(1); ry = rc(2) + u*rd(2);
        qx = rx + t*(X - rx); qy = ry + t*(Y - ry); zr = h*(1-t);
        d = seg_dist(qx, qy, pA, pB);
        hid = hid | (d < a & zr < htop & zr > hbot);
    end
    f = f + reshape(hid, G.n, G.n);
end
f = f / numel(us);
end

function d = seg_dist(qx, qy, A, B)
ab = B - A; t = ((qx - A(1))*ab(1) + (qy - A(2))*ab(2)) / max(dot(ab,ab), 1e-12);
t = min(max(t,0),1);
d = hypot(qx - (A(1) + t*ab(1)), qy - (A(2) + t*ab(2)));
end

% =====================================================================================
function s = oh_hh(th, er, ks)
% Oh, Sarabandi & Ulaby (1992) semi-empirical bare-soil backscatter, HH.  VERIFY against the paper.
st = sin(th); ct = cos(th); q = sqrt(er - st.^2);
Gh = abs((ct - q)./(ct + q)).^2;
Gv = abs((er.*ct - q)./(er.*ct + q)).^2;
G0 = abs((1 - sqrt(er))./(1 + sqrt(er))).^2;
g  = 0.7*(1 - exp(-0.65*ks.^1.8));
sp = 1 - (2*th/pi).^(1./(3*G0)) .* exp(-ks);                 % sqrt(p) = sqrt(sigma_hh/sigma_vv)
s  = g .* sp .* ct.^3 .* (Gv + Gh);
end

function er = topp_eps(mv)
% Topp et al. (1980): real permittivity of mineral soil vs volumetric moisture.
er = 3.03 + 9.3*mv + 146*mv.^2 - 76.7*mv.^3;
end

function f = smooth_field(n, corrPx)
% Zero-mean, unit-std Gaussian random field with Gaussian correlation of ~corrPx pixels.
[kx, ky] = meshgrid(fftfreq(n), fftfreq(n));
H = exp(-2*pi^2*corrPx^2*(kx.^2 + ky.^2));
f = real(ifft2(fft2(randn(n)) .* H));
f = (f - mean(f(:))) / (std(f(:)) + 1e-12);
end

function f = fftfreq(n), f = [0:ceil(n/2)-1, -floor(n/2):-1] / n; end
function y = clip1(y), y = max(min(y, 1), -1); end
