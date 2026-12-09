function out = gen_p452_bp_scenes_2a(outdir, varargin)
% GEN_P452_BP_SCENES_2A  gen_p452_bp_scenes plus a second rail pass at 90 deg (multi-aspect, v4ma).
%   Pass 1 (fields as in v3) looks "north" from y = 0 and moves +x. Pass 2 (fields ending in W) looks
%   "west" from the scene's right edge and moves +y, both rail centres 10 ft from the scene centre
%   (Nick's 2-pass drawing). Pass 2 is simulated and processed in ITS OWN rail frame, exactly like a
%   real second scan, so its images and stack have the same layout as pass 1's:
%       x2 = y - (sceneY0 + sceneW/2),  y2 = sceneW/2 - x     (scene centre -> same pixel)
%   To put a pass-2 image A2 into pass 1's frame:  A1(i, j) = A2(n+1-j, i)   (Python: A2.T[:, ::-1]).
%   Same physical scene (gen_uxo_scenes_2a 'twoView'), same height and beam; its own platform errors
%   and noise. Extra fields: BPW, BPjW, ENVjW, BPTW, ENVSjW, scrW (pass-2 SCR, same target order), acqW.
%GEN_P452_BP_SCENES  P452-style back-projection training data.
%
% Pipeline per scene (mirrors the real lab chain):
%   gen_uxo_scenes (Tier-1 scene: clutter + UXO, exact 3-D scatterer list)
%     -> simulate raw P452 impulse scans (61 rail positions x 1344 real samples)
%          band-pass pulse (measured: ~4.0-4.46 GHz at -10 dB, peak ~4.25 GHz),
%          H-1498 two-way beam (50 deg H-plane elevation, 80 deg E-plane azimuth,
%          30 deg depression), 1/R^2 amplitude, hardware range offset, white noise
%     -> port of sar_processor_p452.run_backprojection
%          slow-time mean removal, Hilbert analytic signal, 4x Fourier interpolation,
%          1.5 ft range gate, Hann aperture taper, time-domain back-projection
%   Outputs on the 64x64 / 20 ft x 20 ft scene grid:
%     X     ground-truth reflectivity (complex)
%     BP    coherent back-projection, nominal rail positions (what autofocus aims for)
%     BPj   coherent back-projection of data taken with platform position errors
%     ENVj  incoherent (envelope-only, phaseless) back-projection of the same jittered data
%
%   gen_p452_bp_scenes('data_bp', 'nScenes', 2000, 'shard', 1)
%   out = gen_p452_bp_scenes('', 'nScenes', 8, 'write', false);    % in memory, previews

p = inputParser;
p.addParameter('nScenes', 2000);
p.addParameter('chunk', 100);
p.addParameter('shard', 1);
p.addParameter('baseSeed', 5000);
p.addParameter('n', 64);
p.addParameter('write', true);
p.addParameter('saveRawEvery', 50);          % keep raw cubes for every k-th scene (0 = none)
% radar / acquisition (from sar_collector_p452.py + measured sidecar)
p.addParameter('dr', 0.0091536);             % m per fast-time sample (32 bins x 1.907 ps)
p.addParameter('nSamp', 1344);               % 0 .. 12.3 m window
p.addParameter('calOffset', 3.0);            % hardware delay [m]; processor removes the same value
p.addParameter('nPos', 61);
p.addParameter('dxRail', 0.02);
p.addParameter('fc', 4.25e9);
p.addParameter('bw10', 0.50e9);              % -10 dB full bandwidth of the pulse spectrum
p.addParameter('depression', 30);            % deg below horizon
p.addParameter('bwEl', [30 45]);             % effective elevation (H-plane) 3 dB beamwidth, drawn per scene.
                                             % Datasheet 50 deg; fit to the 11/08 on-ground scan's range profile gave ~30 deg.
p.addParameter('bwAz', [60 80]);             % effective azimuth (E-plane) beamwidth, drawn per scene (datasheet 80 deg)
p.addParameter('snrDb', [8 30]);             % per-scene raw-data SNR (v3: low end raised from 3 dB). Low end stands in for structured residuals
                                             % (impulse timing jitter on the coupling, moving vegetation) seen in real scans
% platform errors for the jittered acquisition (per scene, std drawn uniformly in range)
p.addParameter('errAlong', [0 0.010]);       % m, along-rail
p.addParameter('errRange', [0 0.020]);       % m, horizontal toward scene
p.addParameter('errVert',  [0 0.020]);       % m, vertical
p.addParameter('errCorrPos', 8);             % correlation length in rail positions
% processor settings (sar_processor_p452.py defaults)
p.addParameter('os', 4);
p.addParameter('gateFt', 1.5);
p.addParameter('hNominalFt', 5.25);         % height the processor assumes (set h_radar_ft = 5.25 in real sidecars)
p.addParameter('sceneOpts', {});            % extra name-value pairs passed to gen_uxo_scenes
p.addParameter('fadeFt', 0.5);
p.addParameter('envR', [0.9 7.9]);           % slant-range window of the saved envelope stack [m]
p.addParameter('envDecim', 4);               % envelope stack decimation (0.915 cm -> 3.66 cm samples)
p.addParameter('scrRadius', 0.20);           % SCR window = target footprint + this margin [m]
p.parse(varargin{:}); P = p.Results;
FT = 0.3048; c0 = 299792458;

N = P.nScenes; n = P.n;
if P.write
    if ~exist(outdir, 'dir'), mkdir(outdir); end
    f = fullfile(outdir, sprintf('p452_bp_shard%03d.h5', P.shard));
    if isfile(f), delete(f); end
    cs = [n n min(64, N)];
    for nm = {'/X_re','/X_im','/BP_re','/BP_im','/BPj_re','/BPj_im','/ENVj','/BPT_re','/BPT_im', ...
              '/BPW_re','/BPW_im','/BPjW_re','/BPjW_im','/ENVjW','/BPTW_re','/BPTW_im'}
        h5create(f, nm{1}, [n n N], 'Datatype','single', 'ChunkSize', cs, 'Deflate', 4);
    end
    nSc = 14; nTg = 10;     % must match sceneNames / targetNames in gen_uxo_scenes
    h5create(f, '/scene', [nSc N], 'Datatype','single');
    h5create(f, '/targets', [4 nTg N], 'Datatype','single');
    [~, nEnv] = env_axis(P);
    h5create(f, '/ENVSj', [P.nPos nEnv N], 'Datatype','single', 'ChunkSize', [P.nPos nEnv min(16,N)], 'Deflate', 4);
    h5create(f, '/scr', [4 N], 'Datatype','single');      % per-target signal-to-clutter ratio [dB], NaN = no target
    h5create(f, '/acq', [7 N], 'Datatype','single');      % snr_db, err_along, err_range, err_vert, height, bw_el, bw_az
    h5create(f, '/ENVSjW', [P.nPos nEnv N], 'Datatype','single', 'ChunkSize', [P.nPos nEnv min(16,N)], 'Deflate', 4);
    h5create(f, '/scrW', [4 N], 'Datatype','single');
    h5create(f, '/acqW', [7 N], 'Datatype','single');
    nRaw = 0; if P.saveRawEvery > 0, nRaw = floor((N-1)/P.saveRawEvery) + 1; end
    if nRaw > 0
        h5create(f, '/raw', [P.nPos P.nSamp nRaw], 'Datatype','single', 'ChunkSize', [P.nPos P.nSamp 1], 'Deflate', 4);
        h5create(f, '/rawj', [P.nPos P.nSamp nRaw], 'Datatype','single', 'ChunkSize', [P.nPos P.nSamp 1], 'Deflate', 4);
        h5create(f, '/raw_index', [1 nRaw], 'Datatype','single');
        h5create(f, '/rawj_err', [P.nPos 3 nRaw], 'Datatype','single');
    end
end

out = struct();
iRaw = 0; t0 = tic;
for c = 1:ceil(N / P.chunk)
    i1 = (c-1)*P.chunk + 1; i2 = min(c*P.chunk, N); m = i2 - i1 + 1;
    [X, L] = gen_uxo_scenes_2a('', 'nScenes', m, 'shard', P.shard*1000 + c, 'baseSeed', P.baseSeed, ...
                            'n', n, 'write', false, 'returnScatterers', true, 'twoView', true, P.sceneOpts{:});
    yc = mean(L.grid.ys); xc2 = L.grid.xs(end) + L.grid.dx/2;   % scene centre y, half width
    toW = @(p) [p(:,2) - yc, xc2 - p(:,1), p(:,3)];              % pass-1 coords -> pass-2 rail frame
    G = L.grid;
    BP = complex(zeros(n,n,m,'single')); BPj = BP; BPT = BP; ENVj = zeros(n,n,m,'single'); acq = zeros(7,m,'single');
    [~, nEnv] = env_axis(P); ENVSj = zeros(P.nPos, nEnv, m, 'single'); scr = nan(4, m, 'single');
    BPW = BP; BPjW = BP; BPTW = BP; ENVjW = ENVj; ENVSjW = ENVSj; scrW = scr; acqW = acq;
    for j = 1:m
        h = double(L.scene(4,j));
        Pj = P; Pj.bwEl = rnd(P.bwEl); Pj.bwAz = rnd(P.bwAz);   % per-scene effective beam
        u = ((0:P.nPos-1) - (P.nPos-1)/2) * P.dxRail;
        % --- nominal acquisition ---
        ant = [u(:), zeros(P.nPos,1), h*ones(P.nPos,1)];
        cube = sim_cube(L.scat{j}, ant, Pj, c0);
        % --- acquisition with platform errors ---
        sa = rnd(P.errAlong); sr = rnd(P.errRange); sv = rnd(P.errVert);
        e = [sa*smooth1(P.nPos, P.errCorrPos), sr*smooth1(P.nPos, P.errCorrPos), sv*smooth1(P.nPos, P.errCorrPos)];
        cubej = sim_cube(L.scat{j}, ant + e, Pj, c0);
        % --- noise (same SNR for both) ---
        snr = rnd(P.snrDb);
        sig = rms(cube(:)); sn = sig / 10^(snr/20);
        cube = cube + sn*randn(size(cube)); cubej = cubej + sn*randn(size(cubej));
        % --- processor (nominal geometry, P.height from the sidecar) ---
        hNom = P.hNominalFt*FT;
        BP(:,:,j)   = single(bp_p452(cube,  hNom, G, P, false));
        [BPj(:,:,j), ENVj(:,:,j)] = bp_pair(cubej, hNom, G, P);
        ENVSj(:,:,j) = single(env_stack(cubej, P));
        % --- target-only image (noise-free, nominal geometry) and true per-target SCR ---
        SC = L.scat{j}; it = SC.src >= 11;
        if any(it)
            SCt.pos = SC.pos(it,:); SCt.amp = SC.amp(it);
            bpt = bp_p452(sim_cube(SCt, ant, Pj, c0), hNom, G, P, false);
            BPT(:,:,j) = single(bpt);
            clut = double(BP(:,:,j)) - bpt;                     % BP is linear in the data: clutter + noise + other objects
            for t = 1:double(L.scene(12,j))
                q = L.targets(t,:,j);
                msk = hypot(G.Xg - q(3), G.Yg - q(4)) <= q(8)/2 + P.scrRadius;
                if any(msk(:))
                    scr(t,j) = 20*log10(max(abs(bpt(msk))) / (sqrt(mean(abs(clut(msk)).^2)) + 1e-30));
                end
            end
        end
        acq(:,j) = [snr sa sr sv h Pj.bwEl Pj.bwAz];
        % ================= pass 2: same scene, second rail, its own frame =================
        SW = L.scatW{j}; SW.pos = toW(SW.pos);
        cube2 = sim_cube(SW, ant, Pj, c0);
        sa2 = rnd(P.errAlong); sr2 = rnd(P.errRange); sv2 = rnd(P.errVert);
        e2 = [sa2*smooth1(P.nPos, P.errCorrPos), sr2*smooth1(P.nPos, P.errCorrPos), sv2*smooth1(P.nPos, P.errCorrPos)];
        cube2j = sim_cube(SW, ant + e2, Pj, c0);
        snr2 = rnd(P.snrDb); sn2 = rms(cube2(:)) / 10^(snr2/20);
        cube2 = cube2 + sn2*randn(size(cube2)); cube2j = cube2j + sn2*randn(size(cube2j));
        BPW(:,:,j) = single(bp_p452(cube2, hNom, G, P, false));
        [BPjW(:,:,j), ENVjW(:,:,j)] = bp_pair(cube2j, hNom, G, P);
        ENVSjW(:,:,j) = single(env_stack(cube2j, P));
        it2 = SW.src >= 11;
        if any(it2)
            SCt2.pos = SW.pos(it2,:); SCt2.amp = SW.amp(it2);
            bpt2 = bp_p452(sim_cube(SCt2, ant, Pj, c0), hNom, G, P, false);
            BPTW(:,:,j) = single(bpt2);
            clut2 = double(BPW(:,:,j)) - bpt2;
            for t = 1:double(L.scene(12,j))
                q = L.targets(t,:,j); qw = toW([q(3) q(4) 0]);
                msk = hypot(G.Xg - qw(1), G.Yg - qw(2)) <= q(8)/2 + P.scrRadius;
                if any(msk(:))
                    scrW(t,j) = 20*log10(max(abs(bpt2(msk))) / (sqrt(mean(abs(clut2(msk)).^2)) + 1e-30));
                end
            end
        end
        acqW(:,j) = [snr2 sa2 sr2 sv2 h Pj.bwEl Pj.bwAz];
        gi = i1 + j - 1;
        if P.write && P.saveRawEvery > 0 && mod(gi-1, P.saveRawEvery) == 0
            iRaw = iRaw + 1;
            h5write(f, '/raw',  single(cube),  [1 1 iRaw], [P.nPos P.nSamp 1]);
            h5write(f, '/rawj', single(cubej), [1 1 iRaw], [P.nPos P.nSamp 1]);
            h5write(f, '/raw_index', single(gi), [1 iRaw], [1 1]);
            h5write(f, '/rawj_err', single(e), [1 1 iRaw], [P.nPos 3 1]);
        end
    end
    if P.write
        st = [1 1 i1]; ct = [n n m];
        h5write(f,'/X_re',real(X),st,ct);   h5write(f,'/X_im',imag(X),st,ct);
        h5write(f,'/BP_re',real(BP),st,ct); h5write(f,'/BP_im',imag(BP),st,ct);
        h5write(f,'/BPj_re',real(BPj),st,ct); h5write(f,'/BPj_im',imag(BPj),st,ct);
        h5write(f,'/ENVj',ENVj,st,ct);
        h5write(f,'/BPT_re',real(BPT),st,ct); h5write(f,'/BPT_im',imag(BPT),st,ct);
        h5write(f,'/ENVSj',ENVSj,[1 1 i1],[P.nPos nEnv m]);
        h5write(f,'/scr',scr,[1 i1],[4 m]);
        h5write(f,'/scene',L.scene,[1 i1],[nSc m]);
        h5write(f,'/targets',L.targets,[1 1 i1],[4 nTg m]);
        h5write(f,'/acq',acq,[1 i1],[7 m]);
        h5write(f,'/BPW_re',real(BPW),st,ct); h5write(f,'/BPW_im',imag(BPW),st,ct);
        h5write(f,'/BPjW_re',real(BPjW),st,ct); h5write(f,'/BPjW_im',imag(BPjW),st,ct);
        h5write(f,'/ENVjW',ENVjW,st,ct);
        h5write(f,'/BPTW_re',real(BPTW),st,ct); h5write(f,'/BPTW_im',imag(BPTW),st,ct);
        h5write(f,'/ENVSjW',ENVSjW,[1 1 i1],[P.nPos nEnv m]);
        h5write(f,'/scrW',scrW,[1 i1],[4 m]);
        h5write(f,'/acqW',acqW,[1 i1],[7 m]);
        fprintf('  scenes %d-%d done (%.0f s elapsed)\n', i1, i2, toc(t0));
    else
        out.X = X; out.BP = BP; out.BPj = BPj; out.ENVj = ENVj; out.L = L; out.acq = acq;
        out.BPT = BPT; out.scr = scr; out.ENVSj = ENVSj;
        out.BPW = BPW; out.BPjW = BPjW; out.ENVjW = ENVjW; out.BPTW = BPTW; out.ENVSjW = ENVSjW;
        out.scrW = scrW; out.acqW = acqW;
    end
end
if P.write
    h5writeatt(f,'/','pixel_m',G.dx); h5writeatt(f,'/','xs',G.xs); h5writeatt(f,'/','ys',G.ys);
    h5writeatt(f,'/scene','names',strjoin(L.sceneNames,','));
    h5writeatt(f,'/targets','names',strjoin(L.targetNames,','));
    h5writeatt(f,'/acq','names','snr_db,err_along_std_m,err_range_std_m,err_vert_std_m,true_height_m,bw_el_deg,bw_az_deg');
    h5writeatt(f,'/','uxo_types',strjoin({L.uxo.name},','));
    [r, ~] = env_axis(P); h5writeatt(f,'/ENVSj','slant_range_m',r); h5writeatt(f,'/ENVSj','rail_x_m',((0:P.nPos-1)-(P.nPos-1)/2)*P.dxRail);
    h5writeatt(f,'/scr','definition',sprintf('20log10(max|BPT| / rms|BP-BPT|) within target footprint + %.2f m',P.scrRadius));
    h5writeatt(f,'/','second_pass','pass 2 looks -x from the scene right edge, moves +y; own frame: x2 = y - yc, y2 = W/2 - x; to pass-1 frame A1(i,j) = A2(n+1-j,i)');
    save(fullfile(outdir, sprintf('params_bp_shard%03d.mat', P.shard)), 'P');
    fprintf('Wrote %s (%d scenes, %.0f s)\n', f, N, toc(t0));
end
end

% =====================================================================================
function cube = sim_cube(SC, ant, P, c0)
% Real passband impulse scans, synthesised in the frequency domain.
fs = c0 / (2*P.dr); Nf = P.nSamp; f = (0:Nf-1) * fs / Nf;
sf = (P.bw10/2) / sqrt(2*log(10));                 % Gaussian spectrum, -10 dB at +/- bw10/2
ib = find(abs(f - P.fc) < 3*sf); fb = f(ib);
Pf = exp(-0.5*((fb - P.fc)/sf).^2);
k4 = -4*log(2);
cube = zeros(size(ant,1), Nf);
pos = SC.pos; amp = SC.amp;
for k = 1:size(ant,1)
    d = pos - ant(k,:); R = sqrt(sum(d.^2, 2)); rho = hypot(d(:,1), d(:,2));
    dep = atan2d(-d(:,3), rho) - P.depression;      % elevation off boresight
    az  = atan2d(d(:,1), d(:,2));                    % azimuth off boresight (boresight = +y)
    Gp  = exp(k4*((dep/P.bwEl).^2 + (az/P.bwAz).^2));% one-way power pattern; two-way amplitude = Gp
    w = amp .* Gp ./ R.^2;
    tau = 2*(R + P.calOffset) / c0;
    S = exp(-2j*pi*fb(:)*tau.') * w;                 % (nb x nScat) * (nScat x 1)
    Sf = zeros(1, Nf); Sf(ib) = Pf(:).' .* S.';
    cube(k,:) = 2*real(ifft(Sf));
end
end

% =====================================================================================
function [Ic, Ie] = bp_pair(cube, h, G, P)
[Ic, Ie] = bp_p452(cube, h, G, P, true);
end

function [Ic, Ie] = bp_p452(cube, h, G, P, wantEnv)
% Port of sar_processor_p452.run_backprojection onto the scene grid.
FT = 0.3048;
[num, Ns] = size(cube);
cube = cube - mean(cube, 1);                                  % slow-time clutter removal
an = hilbert(cube.').';                                       % analytic signal along fast time
spec = fft(an, [], 2); nup = Ns*P.os; pad = zeros(num, nup); keep = floor(Ns/2);
pad(:, 1:keep) = spec(:, 1:keep); pad(:, end-(Ns-keep)+1:end) = spec(:, keep+1:end);
an = ifft(pad, [], 2) * P.os; dr = P.dr / P.os;
r0 = 0 - P.calOffset;                                         % range_start_m - cal_offset_m
slant = r0 + (0:nup-1)*dr;
kk = slant <= (20 + 5)*FT; slant = slant(kk); rp = an(:, kk);
ramp = min(max((slant - P.gateFt*FT) / max(P.fadeFt*FT,1e-6), 0), 1);
rp = rp .* ramp;
x = (0:num-1)*P.dxRail; x = x - mean(x);
wh = hann(num).'; rp = rp .* wh(:);
[CR, GR] = meshgrid(G.xs, G.ys);
lastIdx = numel(slant) - 2;
Ic = complex(zeros(size(CR)));
if wantEnv, re = abs(rp); Ie = zeros(size(CR)); else, Ie = []; end
for k = 1:num
    R = sqrt((CR - x(k)).^2 + GR.^2 + h^2);
    idx = (R(:) - r0) / dr; i0 = floor(idx); fr = (idx - i0).';
    ok = ((i0 >= 0) & (i0 < lastIdx + 1)).'; ii = (min(max(i0, 0), lastIdx) + 1).';   % 1-based row vectors
    v = rp(k, ii) .* (1 - fr) + rp(k, ii + 1) .* fr; v(~ok) = 0;
    Ic = Ic + reshape(v, size(CR));
    if wantEnv
        ve = re(k, ii) .* (1 - fr) + re(k, ii + 1) .* fr; ve(~ok) = 0;
        Ie = Ie + reshape(ve, size(CR));
    end
end
end

function [r, nEnv] = env_axis(P)
% slant-range axis of the saved envelope stack (true range, after the hardware offset)
i0 = ceil((P.envR(1) + P.calOffset) / P.dr); i1 = floor((P.envR(2) + P.calOffset) / P.dr);
nEnv = floor((i1 - i0 + 1) / P.envDecim);
r = ((i0 + (0:nEnv-1)*P.envDecim) + (P.envDecim-1)/2) * P.dr - P.calOffset;
end

function E = env_stack(cube, P)
% Phaseless measurement: per-rail-position envelope |analytic| after slow-time mean removal,
% cropped to envR and block-averaged by envDecim. Keeps the hyperbola shape (cross-range info).
cube = cube - mean(cube, 1);
a = abs(hilbert(cube.').');
i0 = ceil((P.envR(1) + P.calOffset) / P.dr); [~, nEnv] = env_axis(P);
seg = a(:, i0 + 1 : i0 + nEnv*P.envDecim);                  % 0-based sample i0 -> column i0+1
E = squeeze(mean(reshape(seg, size(seg,1), P.envDecim, nEnv), 2));
end

function v = rnd(r), v = r(1) + (r(2)-r(1))*rand; end
function e = smooth1(n, L)
% unit-std smooth random sequence (Gaussian-filtered white noise) + 20% white jitter
g = exp(-0.5*((-3*L:3*L)/L).^2); g = g/sum(g);
e = conv(randn(n + 6*L, 1), g(:), 'same'); e = e(3*L+1:3*L+n);
e = e / (std(e) + 1e-12); e = 0.98*e + 0.2*randn(n,1); e = e / (std(e) + 1e-12);
end
