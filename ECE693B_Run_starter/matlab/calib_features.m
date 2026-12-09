function F = calib_features(bp, env)
%CALIB_FEATURES  Image statistics used to compare simulated and real P452 images.
%   Same definitions as the Python check (numpy-style linear-interpolated percentiles).
%   bp: complex 64x64 coherent BP; env: 64x64 envelope-only BP. Rows = ground range.
%   F = [p10 p50 p90 pctWithin10dB midMinusNear farMinusNear envP10 envCV]
a = abs(double(bp)); a = a / (pct(a(:), 99.5) + 1e-12); d = 20*log10(a + 1e-12);
e = abs(double(env)); e = e / (pct(e(:), 99.5) + 1e-12); de = 20*log10(e + 1e-12);
lit = d(17:end, :); el = e(17:end, :);
F = [pct(lit(:),10), pct(lit(:),50), pct(lit(:),90), 100*mean(lit(:) > -10), ...
     median(reshape(d(33:48,:),[],1)) - median(reshape(d(17:32,:),[],1)), ...
     median(reshape(d(49:64,:),[],1)) - median(reshape(d(17:32,:),[],1)), ...
     pct(reshape(de(17:end,:),[],1), 10), std(el(:))/mean(el(:))];
end

function v = pct(x, p)
x = sort(x(:)); n = numel(x); r = (p/100)*(n-1) + 1; lo = floor(r); hi = min(lo+1, n);
v = x(lo) + (r - lo)*(x(hi) - x(lo));
end
