function preview_p452_bp(pngFile, nShow, shard)
%PREVIEW_P452_BP  Truth vs P452-style back-projection images for a few scenes.
%   Rows: true reflectivity | coherent BP (nominal) | coherent BP (position errors) | envelope-only BP
%   Display follows sar_processor_p452.py: 30log10(R) range gain capped at 20 dB, turbo, 25 dB span.
if nargin < 2, nShow = 5; end
if nargin < 3, shard = 1; end
o = gen_p452_bp_scenes('', 'nScenes', nShow, 'chunk', nShow, 'shard', shard, 'write', false);
G = o.L.grid; FT = 0.3048; ext = [G.xs(1) G.xs(end) G.ys(1) G.ys(end)]/FT;
h = 5.25*FT; slant = sqrt(G.ys(:).^2 + h^2);
rg = 30*log10(slant); rg = min(rg - min(rg), 20);
fig = figure('Visible','off','Color','w','Position',[0 0 300*nShow 1180]);
tl = tiledlayout(fig, 4, nShow, 'TileSpacing','compact','Padding','compact');
rows = {'True reflectivity (50 dB)', 'Coherent BP, nominal', 'Coherent BP, position errors', 'Envelope-only BP, position errors'};
for r = 1:4
    for i = 1:nShow
        ax = nexttile(tl, (r-1)*nShow + i);
        switch r
            case 1, A = abs(double(o.X(:,:,i)));   span = 50; cm = gray;
            case 2, A = abs(double(o.BP(:,:,i)));  span = 25; cm = turbo;
            case 3, A = abs(double(o.BPj(:,:,i))); span = 25; cm = turbo;
            case 4, A = abs(double(o.ENVj(:,:,i))); span = 25; cm = turbo;
        end
        db = 20*log10(A + 1e-12); if r > 1, db = db + rg; end
        imagesc(ax, ext(1:2), ext(3:4), db); axis(ax,'xy','image'); colormap(ax, cm);
        clim(ax, max(db(:)) + [-span 0]); hold(ax,'on');
        nt = o.L.scene(12,i);
        for t = 1:nt
            q = o.L.targets(t,:,i);
            ex = q(3) + [-1 1]*q(8)/2*cosd(q(5)); ey = q(4) + [-1 1]*q(8)/2*sind(q(5));
            plot(ax, ex/FT, ey/FT, 'w-', 'LineWidth', 1.0);
        end
        set(ax,'FontSize',7);
        if r == 1
            a = o.acq(:,i);
            title(ax, sprintf('SNR %.0f dB, err %.1f/%.1f/%.1f cm', a(1), 100*a(2), 100*a(3), 100*a(4)), 'FontSize', 8);
        end
        if i == 1, ylabel(ax, {rows{r}, 'ground range [ft]'}, 'FontSize', 8); end
    end
end
title(tl, 'P452 simulation: 20 ft x 20 ft, 1.2 m rail at 5.0-5.5 ft, 30^o depression (white = true UXO axis)', 'FontSize', 11);
exportgraphics(fig, pngFile, 'Resolution', 100); close(fig);
fprintf('saved %s\n', pngFile);
end
