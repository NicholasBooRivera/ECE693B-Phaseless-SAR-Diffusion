function make_scene_montage_gif(gifFile, nShow, shard)
%MAKE_SCENE_MONTAGE_GIF  Animated GIF of random training scenes and what the radar makes of them.
%   One frame per scene: true reflectivity | coherent BP | envelope-only BP, with the scene's random draws.
if nargin < 1, gifFile = fullfile(fileparts(mfilename('fullpath')), 'deck_anim', 'scene_montage.gif'); end
if nargin < 2, nShow = 10; end
if nargin < 3, shard = 7; end
o = gen_p452_bp_scenes('', 'nScenes', nShow, 'chunk', nShow, 'shard', shard, 'write', false);
G = o.L.grid; FT = 0.3048; ext = [G.xs(1) G.xs(end) G.ys(1) G.ys(end)]/FT;
h = 5.25*FT; slant = sqrt(G.ys(:).^2 + h^2); rg = min(30*log10(slant) - min(30*log10(slant)), 20);
types = {'40 mm grenade','60 mm mortar','81 mm mortar','105 mm projectile','155 mm projectile','2.75 in rocket','4.5 in steel pipe'};
sn = o.L.sceneNames; S = @(nm, i) o.L.scene(strcmp(sn, nm), i);
for i = 1:nShow
    fig = figure('Visible','off','Color','w','Position',[0 0 1500 470]);
    try, fig.Theme = 'light'; catch, end
    tl = tiledlayout(fig, 1, 4, 'TileSpacing','compact','Padding','compact');
    imgs = {abs(double(o.X(:,:,i))), abs(double(o.BP(:,:,i))), abs(double(o.ENVj(:,:,i)))};
    ttl = {'Scene (true reflectivity)', 'Coherent BP (uses phase)', 'Envelope BP (no phase)'};
    for r = 1:3
        ax = nexttile(tl, r);
        db = 20*log10(imgs{r} + 1e-12); span = 25; if r == 1, span = 50; else, db = db + rg; end
        imagesc(ax, ext(1:2), ext(3:4), db); axis(ax, 'xy', 'image');
        if r == 1, colormap(ax, gray); else, colormap(ax, turbo); end
        clim(ax, max(db(:)) + [-span 0]); hold(ax, 'on');
        for t = 1:S('n_targets', i)
            q = o.L.targets(t,:,i);
            plot(ax, q(3)/FT, q(4)/FT, 'o', 'MarkerSize', 12, 'LineWidth', 1.5, 'Color', [1 0.25 0.2]);
        end
        title(ax, ttl{r}, 'FontSize', 13); xlabel(ax, 'cross-range (ft)'); if r == 1, ylabel(ax, 'ground range (ft)'); end
        set(ax, 'FontSize', 11);
    end
    ax = nexttile(tl, 4); axis(ax, 'off');
    a = o.acq(:, i); nt = S('n_targets', i);
    tlist = strings(0);
    for t = 1:nt, tlist(end+1) = "  " + types{o.L.targets(t,2,i)}; end %#ok<AGROW>
    if nt == 0, tlist = "  (empty scene)"; end
    txt = [sprintf("Scene %d of %d: random draws", i, nShow); ""; ...
           sprintf("Soil moisture   %.2f", S('mv', i)); sprintf("Roughness   %.1f mm", 1000*S('s_rms', i)); ...
           sprintf("Clutter gain   %+.0f dB", S('clutter_scale_db', i)); ...
           sprintf("Rocks %d, fragments %d, trees %d", S('n_rocks', i), S('n_frags', i), S('n_trees', i)); ...
           sprintf("Radar height   %.2f ft", S('height', i)/FT); sprintf("SNR   %.0f dB", a(1)); ...
           sprintf("Rail error   %.1f / %.1f / %.1f cm", 100*a(2), 100*a(3), 100*a(4)); ""; ...
           sprintf("UXO (red circles): %d", nt); tlist(:)];
    text(ax, 0, 1, txt, 'Units', 'normalized', 'VerticalAlignment', 'top', 'FontSize', 13, 'FontName', 'Arial');
    fr = getframe(fig); C = fr.cdata; close(fig);
    W = uint8(255*ones(480, 1520, 3)); h0 = min(size(C,1), 480); w0 = min(size(C,2), 1520);
    W(1:h0, 1:w0, :) = C(1:h0, 1:w0, :); [A, map] = rgb2ind(W, 256);
    if i == 1, imwrite(A, map, gifFile, 'gif', 'LoopCount', Inf, 'DelayTime', 2.2);
    else, imwrite(A, map, gifFile, 'gif', 'WriteMode', 'append', 'DelayTime', 2.2); end
end
fprintf('wrote %s\n', gifFile);
end
