function S = calib_sweep_one(sceneOpts, m, seed)
%CALIB_SWEEP_ONE  Generate m scenes with the given scene options and return their features.
%   S = calib_sweep_one({'clutterScaleDb',[5 5]}, 60, 1)  -> m x 8 feature matrix (see calib_features)
o = gen_p452_bp_scenes('', 'nScenes', m, 'chunk', m, 'shard', 900 + seed, 'write', false, ...
                       'sceneOpts', sceneOpts);
S = zeros(m, 8);
for i = 1:m, S(i,:) = calib_features(o.BP(:,:,i), o.ENVj(:,:,i)); end
end
