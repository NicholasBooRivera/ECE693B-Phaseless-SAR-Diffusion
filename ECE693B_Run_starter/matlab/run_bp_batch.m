% RUN_BP_BATCH  Generate the full P452 back-projection training set in 500-scene shards.
% Run from this folder:   run_bp_batch
% or headless in the background (Windows):  matlab -batch "run_bp_batch"
% About 0.45 s per scene on this PC: 20,000 scenes ~ 2.5 h. Existing shards are skipped,
% so it can be stopped and restarted.
here = fileparts(mfilename('fullpath'));
outdir = fullfile(here, 'data_bp_v3');            % v3: lower clutter, target-only BP + SCR, envelope stack
nShards = 40;            % 40 x 500 = 20,000 scenes
for s = 1:nShards
    f = fullfile(outdir, sprintf('p452_bp_shard%03d.h5', s));
    if isfile(f) && isfile(fullfile(outdir, sprintf('params_bp_shard%03d.mat', s)))
        fprintf('shard %d exists, skipping\n', s); continue
    end
    gen_p452_bp_scenes(outdir, 'nScenes', 500, 'shard', s);
end
% held-out test set: different base seed, never used for training
testdir = fullfile(here, 'data_bp_v3_test');
for s = 1:2
    f = fullfile(testdir, sprintf('p452_bp_shard%03d.h5', s));
    if isfile(f) && isfile(fullfile(testdir, sprintf('params_bp_shard%03d.mat', s))), continue, end
    gen_p452_bp_scenes(testdir, 'nScenes', 500, 'shard', s, 'baseSeed', 777000);
end
fprintf('All shards done.\n');
