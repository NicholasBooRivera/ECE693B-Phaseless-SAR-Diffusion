@echo off
REM Resume v4ma: the remaining shards, balanced over three MATLAB processes. Finished shards are skipped.
cd /d "%~dp0"
set M="C:\Program Files\MATLAB\R2026a\bin\matlab.exe"
start "v4ma-r1" /min %M% -batch "run_bp_batch_2a(9:14, [])" -logfile v4ma_resume_1.txt
start "v4ma-r2" /min %M% -batch "run_bp_batch_2a(23:28, [])" -logfile v4ma_resume_2.txt
start "v4ma-r3" /min %M% -batch "run_bp_batch_2a(37:40, 1:2)" -logfile v4ma_resume_3.txt
