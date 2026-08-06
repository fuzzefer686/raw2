clc;
clear variables;
close all;

%% ============================================================
%  BENCHMARK SCRIPT FOR V8 vs V9 (SEEDS 4 TO 10)
%  Mục đích:
%    - Chạy 7 lần tiếp theo tương ứng cho Seed Index 4 đến 10.
%    - Mỗi lần chạy ngẫu nhiên 1 random seed (mainSeed).
%    - Dùng chung mainSeed đó để chạy cả V8 và V9 trong cùng 1 lần.
%    - Lưu toàn bộ log terminal xuất ra vào RESULT_k_V8.txt và RESULT_k_V9.txt.
%% ============================================================

% Số lần chạy và chỉ số seed bắt đầu
numRuns = 7;
seedStartIdx = 4;

% Tạo danh sách 7 ngẫu nhiên seed (1 seed ngẫu nhiên cho mỗi cặp V8/V9)
rng('shuffle');
randomSeeds = randi(1e9, numRuns, 1);

% Thư mục chứa kết quả log
scriptPath = mfilename('fullpath');
if isempty(scriptPath)
    projectRoot = pwd;
else
    projectRoot = fileparts(fileparts(fileparts(scriptPath)));
end
resultDir = fullfile(projectRoot, 'result_v9');

if ~exist(resultDir, 'dir')
    mkdir(resultDir);
end

fprintf('\n====================================================\n');
fprintf('  STARTING BENCHMARK V8 vs V9 FOR SEEDS 4 TO 10\n');
fprintf('====================================================\n');
fprintf('Log Directory: %s\n', resultDir);

for i = 1:numRuns
    seedIdx = seedStartIdx + i - 1;
    currentSeed = randomSeeds(i);
    
    fprintf('\n====================================================\n');
    fprintf('  RUN %d/7 | Seed Index: %d | Generated Seed: %d\n', i, seedIdx, currentSeed);
    fprintf('====================================================\n');
    
    %% ------------------- RUN CODE V8 -------------------
    v8LogFile = fullfile(resultDir, sprintf('RESULT_%d_V8.txt', seedIdx));
    if exist(v8LogFile, 'file')
        delete(v8LogFile);
    end
    
    fprintf('[%d/7] Running V8 with seed %d ...\n', i, currentSeed);
    
    diary(v8LogFile);
    diary on;
    
    % Chuẩn bị biến chạy cho V8
    mainSeed = currentSeed;
    useFixedSeed = true;
    
    try
        maincodev8nUser;
    catch ME
        fprintf('\n[ERROR] V8 run failed at seed %d: %s\n', currentSeed, ME.message);
    end
    
    diary off;
    fprintf('[%d/7] Saved V8 output -> RESULT_%d_V8.txt\n', i, seedIdx);
    
    % Xóa bớt biến trung gian giữ lại thông số benchmark
    clearvars -except numRuns seedStartIdx randomSeeds projectRoot resultDir i seedIdx currentSeed;
    
    %% ------------------- RUN CODE V9 -------------------
    v9LogFile = fullfile(resultDir, sprintf('RESULT_%d_V9.txt', seedIdx));
    if exist(v9LogFile, 'file')
        delete(v9LogFile);
    end
    
    fprintf('[%d/7] Running V9 with seed %d ...\n', i, currentSeed);
    
    diary(v9LogFile);
    diary on;
    
    % Chuẩn bị biến chạy cho V9
    mainSeed = currentSeed;
    useFixedSeed = true;
    
    try
        maincodeV9_cache_dts;
    catch ME
        fprintf('\n[ERROR] V9 run failed at seed %d: %s\n', currentSeed, ME.message);
    end
    
    diary off;
    fprintf('[%d/7] Saved V9 output -> RESULT_%d_V9.txt\n', i, seedIdx);
    
    % Xóa bớt biến trung gian trước lần chạy tiếp theo
    clearvars -except numRuns seedStartIdx randomSeeds projectRoot resultDir i;
end

fprintf('\n====================================================\n');
fprintf('  ALL 7 RUNS (SEEDS 4..10) COMPLETED SUCCESSFULLY!\n');
fprintf('====================================================\n');
