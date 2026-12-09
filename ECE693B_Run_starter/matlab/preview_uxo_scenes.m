function preview_uxo_scenes(pngFile, nShow, seedShard)
%PREVIEW_UXO_SCENES  Render a grid of example scenes (dB magnitude) with target outlines.
%   preview_uxo_scenes('uxo_preview.png', 12, 1)
if nargin < 2, nShow = 12; end
if nargin < 3, seedShard = 1; end
[X, L] = gen_uxo_scenes('', 'nScenes', nShow, 'shard', seedShard, 'write', false);
G = L.grid; ext = [G.xs(1) G.xs(end) G.ys(1) G.ys(end)] / 0.3048;   % feet
fig = figure('Visible','off','Color','w','Position',[0 0 1500 1150]);
tl = tiledlayout(fig, 3, ceil(nShow/3), 'TileSpacing','compact','Padding','compact');
for i = 1:nShow
    ax = nexttile(tl);
    db = 20*log10(abs(double(X(:,:,i))) + 1e-6);
    imagesc(ax, ext(1:2), ext(3:4), db); axis(ax, 'xy', 'image'); colormap(ax, gray);
    clim(ax, max(db(:)) + [-50 0]); hold(ax, 'on');
    s = L.scene(:,i); nt = s(12); lbl = '';
    for t = 1:nt
        r = L.targets(t,:,i); ty = L.uxo(r(2)).name;
        ex = r(3) + [-1 1]*r(8)/2*cosd(r(5)); ey = r(4) + [-1 1]*r(8)/2*sind(r(5));
        plot(ax, ex/0.3048, ey/0.3048, 'r-', 'LineWidth', 0.8);
        lbl = [lbl ' ' strrep(strtok(ty,'_'),'projectile','proj')];  %#ok<AGROW>
    end
    title(ax, sprintf('mv=%.2f s=%.1fcm |%s', s(1), 100*s(2), lbl), 'FontSize', 8);
    if i == 1, xlabel(ax,'cross-range [ft]'); ylabel(ax,'ground range [ft]'); end
end
title(tl, 'Tier-1 UXO scenes: |reflectivity| in dB (50 dB span), red = true UXO axis', 'FontSize', 11);
exportgraphics(fig, pngFile, 'Resolution', 110); close(fig);
fprintf('saved %s\n', pngFile);
end
