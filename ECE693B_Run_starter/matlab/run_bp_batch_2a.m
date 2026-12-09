function run_bp_batch_2a(trainShards, testShards)
% RUN_BP_BATCH_2A  Two-direction (multi-aspect) P452 training set, v4ma, in 500-scene shards.
%   Same scenes, radar and processing as v3 (data_bp_v3), plus a second rail pass at 90 deg for every
%   scene (gen_p452_bp_scenes_2a). About 1.0 s per scene for both passes on this PC.
%   run_bp_batch_2a(1:40, 1:2)          % everything in one MATLAB (about 6 h)
%   run_bp_batch_2a(1:14, [])           % or split over several MATLAB processes (see launch_v4ma.bat)
% Existing shards are skipped, so it can be stopped and restarted.
if nargin < 1, trainShards = 1:40; end
if nargin < 2, testShards = 1:2; end
here = fileparts(mfilename('fullpath'));
outdir = fullfile(here, 'data_bp_v4ma');
for s = trainShards
    f = fullfile(outdir, sprintf('p452_bp_shard%03d.h5', s));
    if isfile(f) && isfile(fullfile(outdir, sprintf('params_bp_shard%03d.mat', s)))
        fprintf('shard %d exists, skipping\n', s); continue
    end
    gen_p452_bp_scenes_2a(outdir, 'nScenes', 500, 'shard', s, 'saveRawEvery', 0);
end
testdir = fullfile(here, 'data_bp_v4ma_test');      % different base seed, never used for training
for s = testShards
    f = fullfile(testdir, sprintf('p452_bp_shard%03d.h5', s));
    if isfile(f) && isfile(fullfile(testdir, sprintf('params_bp_shard%03d.mat', s))), continue, end
    gen_p452_bp_scenes_2a(testdir, 'nScenes', 500, 'shard', s, 'baseSeed', 777000, 'saveRawEvery', 0);
end
fprintf('run_bp_batch_2a done: train %s, test %s\n', mat2str(trainShards), mat2str(testShards));
end
