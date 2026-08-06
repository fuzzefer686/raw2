clc;
clear variables;
close all;

% Compare:
%   1) optimizeTrajectory_FA_SWIPT_clean
%   2) optimizeTrajectory_FA_SWIPT_fast
%
% Metrics:
%   - stepMin: min-rate at each mission step
%   - bestHistory: convergence history of best fitness

rng(1);

%% Environment
enWidth  = 300;
enLength = 300;

noUsers = 3;
noBS = 3;

xUAV_S = 150;
yUAV_S = enLength;
zUAV_S = 30;

xUAV_E = 150;
yUAV_E = 0;
zUAV_E = 30;

xBS = [300,   0, 300];
yBS = [300, 150,   0];
zBS = [ 20,  30,  25];

xUser = zeros(1, noUsers);
yUser = zeros(1, noUsers);
zUser = zeros(1, noUsers);

for i = 1:noUsers
    xUser(i) = randi([enWidth/4,  3*enWidth/4]);
    yUser(i) = randi([enLength/4, 3*enLength/4]);
    zUser(i) = 0;
end

stepsVec = enLength:-15:0;
numSteps = numel(stepsVec);

%% SWIPT and channel parameters
Pr = 46;
pr = (10^-3) * db2pow(Pr);

Tslot = 1e-6;
phy = 0.9;
neta = 0.9;

etaPath = 2.5;
b0 = db2pow(-30);

K_min = 4;
K_max = 12;

A1 = db2pow(K_min);
A2 = (2/pi) * log(db2pow(K_max) / A1);

gLoS = 1;
gNLoSUsers = sqrt(1/2) * (randn(1, noUsers) + 1i * randn(1, noUsers));
gNLoSBS    = sqrt(1/2) * (randn(1, noBS)    + 1i * randn(1, noBS));

%% Simulation struct
sim = struct();

sim.numSteps = numSteps;
sim.stepsVec = stepsVec;

sim.xStart = xUAV_S;
sim.zStart = zUAV_S;
sim.xEnd   = xUAV_E;
sim.zEnd   = zUAV_E;

sim.x_min = 75;
sim.x_max = 225;
sim.z_min = 15;
sim.z_max = 45;

sim.dxMax = 75;
sim.dzMax = 10;

sim.noUsers = noUsers;
sim.noBS = noBS;

sim.xUser = xUser;
sim.yUser = yUser;
sim.zUser = zUser;

sim.xBS = xBS;
sim.yBS = yBS;
sim.zBS = zBS;

sim.etaPath = etaPath;
sim.b0 = b0;
sim.A1 = A1;
sim.A2 = A2;
sim.gLoS = gLoS;
sim.gNLoSUsers = gNLoSUsers;
sim.gNLoSBS = gNLoSBS;

sim.pr = pr;
sim.phy = phy;
sim.neta = neta;
sim.Tslot = Tslot;

sim.bigPenalty = 1e12;
sim.lambdaMean = 0.05;
sim.lambdaSmooth = 0;
sim.pMin = 1e-3;
sim.pMax = 1.0;
sim.jointAlphaRepair = 'noma';
sim.fitnessStepMode = 'internal';

%% FA settings
% Increase these two values for final experiments.
numParticles = 40;
maxIter = 100;
algorithmSeed = 11;

optsClean = struct();
optsClean.numParticles = numParticles;
optsClean.maxIter = maxIter;
optsClean.alpha = 0.2;
optsClean.alphaDamp = 0.98;
optsClean.beta0 = 1.0;
optsClean.gamma = 1 / ((sim.x_max - sim.x_min)^2 + (sim.z_max - sim.z_min)^2);
optsClean.plotIter1Brightness = true;

optsFast = struct();
optsFast.numParticles = numParticles;
optsFast.maxIter = maxIter;
optsFast.alpha = 0.1;
optsFast.alphaDamp = 0.92;
optsFast.beta0 = 1.0;
optsFast.gamma = 5e-4;
optsFast.topKAttractors = 6;
optsFast.eliteKeep = 4;
optsFast.useParallel = false;

%% Run FA_clean
fprintf('\n========== FA_clean ==========\n');
rng(algorithmSeed);
timerClean = tic;
faClean = optimizeTrajectory_FA_SWIPT_clean(sim, optsClean);
timeClean = toc(timerClean);

%% Run FA_Fast
fprintf('\n========== FA_Fast ==========\n');
rng(algorithmSeed);
timerFast = tic;
faFast = optimizeTrajectory_FA_SWIPT_fast(sim, optsFast);
timeFast = toc(timerFast);

%% Summary
summaryTable = makeSummaryTable(faClean, timeClean, faFast, timeFast);
speedupFastVsClean = timeClean / max(timeFast, eps);

fprintf('\n========== FA SUMMARY ==========\n');
disp(summaryTable);

fprintf('\n========== RUNTIME SUMMARY ==========\n');
fprintf('FA_clean runtime: %.4f seconds\n', timeClean);
fprintf('FA_Fast runtime : %.4f seconds\n', timeFast);
fprintf('Speedup FA_Fast vs FA_clean: %.4fx\n', speedupFastVsClean);

fprintf('\nUser positions [x; y; z]:\n');
disp([xUser; yUser; zUser]);

fprintf('BS positions [x; y; z]:\n');
disp([xBS; yBS; zBS]);

fprintf('\nFA_Fast - FA_clean internal min-rate delta: %.4e bps\n', ...
    faFast.minInternal - faClean.minInternal);
fprintf('FA_Fast - FA_clean best fitness delta: %.4e bps\n', ...
    faFast.bestFitness - faClean.bestFitness);

%% Figure 1: Min-rate comparison
figure('Name', 'FA min-rate comparison');
plot(1:sim.numSteps, faClean.stepMin, 'r-o', ...
    'LineWidth', 1.4, 'MarkerSize', 5);
hold on;
plot(1:sim.numSteps, faFast.stepMin, 'c-s', ...
    'LineWidth', 1.4, 'MarkerSize', 5);

grid on;
xlabel('Mission step');
ylabel('Minimum achievable rate among users (bps)');
title('Min-rate comparison: FA\_clean vs FA\_Fast');
legend('FA\_clean', 'FA\_Fast', 'Location', 'best');

%% Figure 2: Convergence comparison
figure('Name', 'FA convergence comparison');
xClean = 0:(numel(faClean.bestHistory) - 1);
xFast = 0:(numel(faFast.bestHistory) - 1);

plot(xClean, faClean.bestHistory, 'r-', 'LineWidth', 1.5);
hold on;
plot(xFast, faFast.bestHistory, 'c-', 'LineWidth', 1.5);

grid on;
xlabel('Iteration');
ylabel('Best fitness (bps)');
title('Convergence comparison: FA\_clean vs FA\_Fast');
legend('FA\_clean', 'FA\_Fast', 'Location', 'best');

%% Figure 3: Runtime comparison
figure('Name', 'FA runtime comparison');
runtimeValues = [timeClean, timeFast];

bar(runtimeValues, 0.45);
grid on;
set(gca, 'XTick', 1:2, ...
    'XTickLabel', {'FA\_clean', 'FA\_Fast'}, ...
    'TickLabelInterpreter', 'tex');
xlabel('Algorithm');
ylabel('Runtime (seconds)');
title('Runtime comparison: FA\_clean vs FA\_Fast');

ylim([0, max(runtimeValues) * 1.15 + eps]);
for k = 1:numel(runtimeValues)
    text(k, runtimeValues(k), sprintf('%.3f s', runtimeValues(k)), ...
        'HorizontalAlignment', 'center', ...
        'VerticalAlignment', 'bottom');
end

compareFAResults = struct();
compareFAResults.sim = sim;
compareFAResults.optsClean = optsClean;
compareFAResults.optsFast = optsFast;
compareFAResults.faClean = faClean;
compareFAResults.faFast = faFast;
compareFAResults.timeClean = timeClean;
compareFAResults.timeFast = timeFast;
compareFAResults.speedupFastVsClean = speedupFastVsClean;
compareFAResults.summaryTable = summaryTable;

%% Local helper functions
function summaryTable = makeSummaryTable(faClean, timeClean, faFast, timeFast)
    algorithm = {'FA_clean'; 'FA_Fast'};

    bestFitness = [faClean.bestFitness; faFast.bestFitness];
    globalMinRate = [min(faClean.stepMin); min(faFast.stepMin)];
    internalMinRate = [getFieldOrNaN(faClean, 'minInternal'); ...
                       getFieldOrNaN(faFast, 'minInternal')];
    meanMinRate = [mean(faClean.stepMin); mean(faFast.stepMin)];
    internalMeanRate = [getFieldOrNaN(faClean, 'meanInternal'); ...
                        getFieldOrNaN(faFast, 'meanInternal')];
    finalConvergence = [faClean.bestHistory(end); faFast.bestHistory(end)];
    runtimeSec = [timeClean; timeFast];
    feasible = [logical(faClean.isFeasible); logical(faFast.isFeasible)];
    penalty = [getFieldOrNaN(faClean, 'penalty'); getFieldOrNaN(faFast, 'penalty')];

    summaryTable = table(algorithm, bestFitness, globalMinRate, ...
        internalMinRate, meanMinRate, internalMeanRate, finalConvergence, ...
        runtimeSec, feasible, penalty);
end

function value = getFieldOrNaN(s, fieldName)
    if isfield(s, fieldName) && ~isempty(s.(fieldName))
        value = s.(fieldName);
    else
        value = NaN;
    end

    value = value(1);
end
