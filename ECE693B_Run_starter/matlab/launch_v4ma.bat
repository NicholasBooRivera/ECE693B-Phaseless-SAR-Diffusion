@echo off
REM Start the two-direction (v4ma) data generation in three background MATLAB processes.
REM Logs: v4ma_log_1.txt .. v4ma_log_3.txt in this folder. Safe to run again: finished shards are skipped.
cd /d "%~dp0"
set M="C:\Program Files\MATLAB\R2026a\bin\matlab.exe"
start "v4ma-1" /min %M% -batch "run_bp_batch_2a(1:14, [])" -logfile v4ma_log_1.txt
start "v4ma-2" /min %M% -batch "run_bp_batch_2a(15:28, [])" -logfile v4ma_log_2.txt
start "v4ma-3" /min %M% -batch "run_bp_batch_2a(29:40, 1:2)" -logfile v4ma_log_3.txt
