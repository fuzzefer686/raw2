clc;
close all;

%% Khoi tao moi truong
% Set useFixedSeed = true de lap lai y nguyen mot moi truong/random stream.
if ~exist('useFixedSeed', 'var')
    useFixedSeed = true;
end
if ~exist('mainSeed', 'var')
    mainSeed = 2026;
end

if useFixedSeed
    rng(mainSeed, 'twister');
else
    rng('shuffle');
end


enWidth  = 300;
enLength = 300;
enHeight = 60;

noUsers = 5;
noBS = 3;

%% Diem dau / diem cuoi UAV
xUAV_S = 150;
yUAV_S = enLength;
zUAV_S = 30;

xUAV_E = 150;
yUAV_E = 0;
zUAV_E = 30;

%% Vi tri BS
xBS = [300,   0, 300];
yBS = [300, 150,   0];
zBS = [ 20,  30,  25];

%% Vi tri users
xUser = zeros(1, noUsers);
yUser = zeros(1, noUsers);
zUser = zeros(1, noUsers);

for i = 1:noUsers
    xUser(i) = randi([enWidth/4,  3*enWidth/4]);
    yUser(i) = randi([enLength/4, 3*enLength/4]);
    zUser(i) = 0;
end

%% Thong so Cache & DTS
cr = 0.35;
tauMin = 0.01; % at least 5% transfer time
tauMax = 0.99; % at max 99% transfer time

fprintf('\n================ SCENARIO INFO ================\n');
fprintf('mainSeed = %d | noUsers = %d | noBS = %d | Cache Ratio cr = %.2f | DTS Tau Range = [%.2f, %.2f]\n', mainSeed, noUsers, noBS, cr, tauMin, tauMax);
fprintf('xUser = '); disp(xUser);
fprintf('yUser = '); disp(yUser);


%% Chia step 
stepsVec = enLength:-15:0;
numSteps = numel(stepsVec);

%% Thong so SWIPT
Pr = 46;                         % dBm
pr = (10^-3) * db2pow(Pr);       % W

Tslot = 1e-6;
phy = 0.9;
neta = 0.9;

%% Thong so kenh
etaPath = 2.5;
b0 = db2pow(-30);

K_min = 4;
K_max = 12;

A1 = db2pow(K_min);
A2 = (2/pi) * log(db2pow(K_max) / A1);

gLoS = 1;

gNLoSUsers = sqrt(1/2) * (randn(1, noUsers) + 1i * randn(1, noUsers));
gNLoSBS    = sqrt(1/2) * (randn(1, noBS)    + 1i * randn(1, noBS));

%% Dong goi vao struct sim
sim = struct();

sim.numSteps = numSteps;
sim.stepsVec = stepsVec;

sim.xStart = xUAV_S;
sim.zStart = zUAV_S;
sim.xEnd   = xUAV_E;
sim.zEnd   = zUAV_E;

bsMargin = 50;

sim.xBS_min = max(0, xBS - bsMargin);
sim.xBS_max = min(enWidth, xBS + bsMargin);

sim.yBS_min = max(0, yBS - bsMargin);
sim.yBS_max = min(enLength, yBS + bsMargin);

%Cache+DTS(tau)
sim.cr = cr;
sim.tauMin = tauMin;
sim.tauMax = tauMax;

% Giu endpoint UAV khong tham gia fitness
sim.fitnessStepMode = 'internal';

% Bien khong gian bay
sim.x_min = 75;
sim.x_max = 225;
sim.z_min = 15;
sim.z_max = 45;

% Gioi han moi step bay
sim.dxMax = 75;
sim.dzMax = 30;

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
sim.lambdaFair = 0.1;      % Jain/fairness penalty
sim.pMin = 1e-3;
sim.pMax = 1.0;
sim.jointAlphaRepair = 'noma';

%% Tao baseline
xBase = linspace(xUAV_S, xUAV_E, numSteps);
zBase = linspace(zUAV_S, zUAV_E, numSteps);

particleBase = [xBase(2:end-1), zBase(2:end-1)];

[fitBase, resBase] = evaluateTrajectory_SWIPT_clean(particleBase, sim);

%% Joint PSO-SWIPT toan quy dao
optsJoint = struct();

optsJoint.numParticles = 120;
optsJoint.maxIter = 1000;

optsJoint.w = 0.7;
optsJoint.c1 = 1.5;
optsJoint.c2 = 1.5;

fprintf('\nGLOBAL JOINT PSO-SWIPT\n');

trajJoint = optimizeTrajectory_JointPSO_SWIPT_clean_V9(sim, optsJoint);

%% Lay ket qua Joint
achRate_Joint = trajJoint.achRate;
minRate_Joint = trajJoint.stepMin;
pt_Joint = trajJoint.pt;
alpha_Joint = trajJoint.alphaTrace;
alphaOrd_Joint = trajJoint.alphaOrdTrace;


alphaPolishSamples = max(500, 250 * noUsers);

%% Control flags for algorithm execution
runJointBS = true;  % Set to true to run Full Joint+BS PSO
runIPSO    = true;  % Set to true to run Full Joint+BS IPSO

%%  JOINT + BS OPTIMIZATION
if runJointBS
    optsFull = struct();

    optsFull.numParticles = 400;
    optsFull.maxIter = 1000;

    optsFull.w = 0.7;
    optsFull.c1 = 1.5;
    optsFull.c2 = 1.5;

    seedAlgo   = 151459287;
    seedPolish = 152459287;

    fprintf('\nFULL JOINT+BS PSO\n');

    rng(seedAlgo, 'twister');
    trajFullRaw = optimizeTrajectory_JointBS_PSO_SWIPT_clean_V9(sim, optsFull);

    rng(seedPolish, 'twister');
    trajFullAlpha = polishAlphaAllSteps_JointBS_V9(trajFullRaw, sim, alphaPolishSamples);
    trajFull = polishTauAllSteps_JointBS_V9(trajFullAlpha, sim, 100);
end

%% FULL JOINT+BS IPSO OPTIMIZATION 
if runIPSO
    optsIPSO = struct();
    optsIPSO.numParticles = 400;
    optsIPSO.maxIter = 1000;

    % Các tham số IPSO
    optsIPSO.w_max = 0.9;
    optsIPSO.w_min = 0.4;
    % Adaptive mutation
    optsIPSO.mutRateLow = 0.02;
    optsIPSO.mutParticleRateLow = 0.05;

    optsIPSO.mutRateHigh = 0.08;
    optsIPSO.mutParticleRateHigh = 0.20;

    optsIPSO.stallIter = 100;
    optsIPSO.eliteRate = 0.05;

    optsIPSO.sigmaScaleLow = 0.03;
    optsIPSO.sigmaScaleHigh = 0.05;

    optsIPSO.c1 = 1.5;
    optsIPSO.c2 = 1.5;

    fprintf('\nFULL JOINT+BS IPSO (Improved PSO)\n');

    rng(seedAlgo, 'twister');
    trajIPSORaw = optimizeTrajectory_JointBS_IPSO_SWIPT_clean_V9(sim, optsIPSO);

    rng(seedPolish, 'twister');
    trajIPSOAlpha = polishAlphaAllSteps_JointBS_V9(trajIPSORaw, sim, alphaPolishSamples);
    trajIPSO = polishTauAllSteps_JointBS_V9(trajIPSOAlpha, sim, 100);
end

%% Baseline vs Joint vs Full Joint+BS
fprintf('\nFINAL RESULT\n');
fprintf('V8 settings: noUsers = %d, noBS = %d, lambdaMean = %.4f, lambdaFair = %.4f, useFixedSeed = %d\n', noUsers, noBS, sim.lambdaMean, sim.lambdaFair, useFixedSeed);

fprintf('\nBaseline straight trajectory\n');
fprintf('Baseline fitness          = %.12e\n', fitBase);
fprintf('Baseline global minRate   = %.12e\n', min(resBase.stepMin));
fprintf('Baseline mean minRate     = %.12e\n', mean(resBase.stepMin));
fprintf('Baseline mean pt          = %.4e W, %.4f dBm\n', mean(resBase.pt), 10*log10(mean(resBase.pt)/1e-3));
fprintf('Baseline roughNorm        = %.4f\n', resBase.roughNorm);

fprintf('\nJoint PSO-SWIPT without BS optimization (V9)\n');
fprintf('Joint fitness             = %.12e\n', trajJoint.bestFitness);
fprintf('Joint minInternal         = %.12e\n', trajJoint.minInternal);
fprintf('Joint meanInternal        = %.12e\n', trajJoint.meanInternal);
fprintf('Joint global minRate      = %.12e\n', min(trajJoint.stepMin));
fprintf('Joint mean pt             = %.4e W, %.4f dBm\n', mean(trajJoint.pt), 10*log10(mean(trajJoint.pt)/1e-3));
if isfield(trajJoint, 'tau'), fprintf('Joint mean tau (DTS)      = %.4f (min: %.4f, max: %.4f)\n', mean(trajJoint.tau), min(trajJoint.tau), max(trajJoint.tau)); end
fprintf('Joint penalty             = %.4e\n', trajJoint.penalty);
fprintf('Joint feasible            = %d\n', trajJoint.isFeasible);
fprintf('Joint roughNorm           = %.4f\n', trajJoint.roughNorm);

if exist('trajFull', 'var')
    fprintf('\nFull Joint PSO-SWIPT with BS optimization (V9)\n');
    fprintf('Full fitness              = %.12e\n', trajFull.bestFitness);
    fprintf('Full minFit               = %.12e\n', trajFull.minFit);
    fprintf('Full meanFit              = %.12e\n', trajFull.meanFit);
    fprintf('Full global minRate       = %.12e\n', min(trajFull.stepMin));
    fprintf('Full mean pt              = %.4e W, %.4f dBm\n', mean(trajFull.pt), 10*log10(mean(trajFull.pt)/1e-3));
    if isfield(trajFull, 'tau'), fprintf('Full mean tau (DTS)       = %.4f (min: %.4f, max: %.4f)\n', mean(trajFull.tau), min(trajFull.tau), max(trajFull.tau)); end
    fprintf('Full penalty              = %.4e\n', trajFull.penalty);
    fprintf('Full feasible             = %d\n', trajFull.isFeasible);
    fprintf('Full roughNorm            = %.4f\n', trajFull.roughNorm);
end

if exist('trajIPSO', 'var')
    fprintf('\nFull Joint IPSO-SWIPT with BS optimization (V9)\n');
    fprintf('IPSO fitness              = %.12e\n', trajIPSO.bestFitness);
    fprintf('IPSO minFit               = %.12e\n', trajIPSO.minFit);
    fprintf('IPSO meanFit              = %.12e\n', trajIPSO.meanFit);
    fprintf('IPSO global minRate       = %.12e\n', min(trajIPSO.stepMin));
    fprintf('IPSO mean pt              = %.4e W, %.4f dBm\n', mean(trajIPSO.pt), 10*log10(mean(trajIPSO.pt)/1e-3));
    if isfield(trajIPSO, 'tau'), fprintf('IPSO mean tau (DTS)       = %.4f (min: %.4f, max: %.4f)\n', mean(trajIPSO.tau), min(trajIPSO.tau), max(trajIPSO.tau)); end
    fprintf('IPSO penalty              = %.4e\n', trajIPSO.penalty);
    fprintf('IPSO feasible             = %d\n', trajIPSO.isFeasible);
    fprintf('IPSO roughNorm            = %.4f\n', trajIPSO.roughNorm);
end

if exist('trajFull', 'var')
    fprintf('\nImprovement\n');
    fprintf('Full - Baseline global minRate gain = %.12e\n', min(trajFull.stepMin) - min(resBase.stepMin));
    fprintf('Full - Joint fitness gain           = %.12e\n', trajFull.bestFitness - trajJoint.bestFitness);
    fprintf('Full - Joint minInternal gain       = %.12e\n', trajFull.minFit - trajJoint.minInternal);
    fprintf('Full - Joint meanInternal gain      = %.12e\n', trajFull.meanFit - trajJoint.meanInternal);

    fprintf('\nInitial BS positions [x; y; z]:\n');
    disp([sim.xBS; sim.yBS; sim.zBS]);

    fprintf('Optimized BS positions [x; y; z]:\n');
    disp([trajFull.xBS; trajFull.yBS; trajFull.zBS]);

    fprintf('BS movement distance from initial:\n');
    bsMoveFull = sqrt((trajFull.xBS - sim.xBS).^2 + (trajFull.yBS - sim.yBS).^2);
    disp(bsMoveFull);
end

%% Internal objective check: dung fitIdx noi bo
idx = 2:(sim.numSteps-1);
joint_min = min(trajJoint.stepMin(idx));
joint_mean = mean(trajJoint.stepMin(idx));
joint_raw = joint_min + sim.lambdaMean * joint_mean;

fprintf('\n=== INTERNAL OBJECTIVE CHECK ===\n');
fprintf('Joint no-BS | min %.4e | mean %.4e | rawObj %.4e | fitness %.4e | meanPt %.4e\n', ...
    joint_min, joint_mean, joint_raw, trajJoint.bestFitness, mean(trajJoint.pt));

if exist('trajFull', 'var')
    pso_min = min(trajFull.stepMin(idx));
    pso_mean = mean(trajFull.stepMin(idx));
    pso_raw = pso_min + sim.lambdaMean * pso_mean;
    fprintf('Full PSO    | min %.4e | mean %.4e | rawObj %.4e | fitness %.4e | meanPt %.4e\n', ...
        pso_min, pso_mean, pso_raw, trajFull.bestFitness, mean(trajFull.pt));
end

if exist('trajIPSO', 'var')
    ipso_min = min(trajIPSO.stepMin(idx));
    ipso_mean = mean(trajIPSO.stepMin(idx));
    ipso_raw = ipso_min + sim.lambdaMean * ipso_mean;
    fprintf('Full IPSO   | min %.4e | mean %.4e | rawObj %.4e | fitness %.4e | meanPt %.4e\n', ...
        ipso_min, ipso_mean, ipso_raw, trajIPSO.bestFitness, mean(trajIPSO.pt));
end

fprintf('\n=== FAIRNESS CHECK ON INTERNAL STEPS ===\n');
printFairnessMetric('Joint no-BS', trajJoint.achRate(idx, :));
if exist('trajFull', 'var')
    printFairnessMetric('Full PSO', trajFull.achRate(idx, :));
end
if exist('trajIPSO', 'var')
    printFairnessMetric('Full IPSO', trajIPSO.achRate(idx, :));
end

colorBaseline = [0.0000 0.4470 0.7410];   % Xanh biển
colorJoint    = [0.8500 0.3250 0.0980];   % Cam
colorFull     = [0.4660 0.6740 0.1880];   % Xanh lá (PSO thường)
colorIPSO     = [0.6350 0.0780 0.1840];   % Đỏ mận (IPSO)

stepAxis = 1:numSteps;

%% FIGURE 1: Trajectory comparison
figure(1); clf; hold on;

% Users
hUser = plot3(xUser, yUser, zUser, 'k*', 'LineWidth', 2, 'MarkerSize', 8);
for u = 1:noUsers
    text(xUser(u)+3, yUser(u)+3, zUser(u)+3, ['GU', num2str(u)]);
end

% Initial BS
hInitBS = plot3(sim.xBS, sim.yBS, sim.zBS, 'k^', 'LineWidth', 2, 'MarkerSize', 9);
for b = 1:noBS
    plot3([sim.xBS(b), sim.xBS(b)], ...
          [sim.yBS(b), sim.yBS(b)], ...
          [0, sim.zBS(b)], ...
          'k-', 'LineWidth', 1.2);
end

legHandles = [hUser, hInitBS];
legLabels  = {'Ground Users', 'Initial BS'};

if exist('trajFull', 'var')
    hOptBS_PSO = plot3(trajFull.xBS, trajFull.yBS, trajFull.zBS, 'p', ...
        'Color', colorFull, 'MarkerFaceColor', colorFull, 'LineWidth', 2, 'MarkerSize', 10);
    for b = 1:noBS
        plot3([trajFull.xBS(b), trajFull.xBS(b)], ...
              [trajFull.yBS(b), trajFull.yBS(b)], ...
              [0, trajFull.zBS(b)], ...
              '-', 'Color', colorFull, 'LineWidth', 1.5);
    end
    legHandles = [legHandles, hOptBS_PSO];
    legLabels  = [legLabels, {'Opt BS (PSO)'}];
end

if exist('trajIPSO', 'var')
    hOptBS_IPSO = plot3(trajIPSO.xBS, trajIPSO.yBS, trajIPSO.zBS, 'h', ...
        'Color', colorIPSO, 'MarkerFaceColor', colorIPSO, 'LineWidth', 2, 'MarkerSize', 12);
    for b = 1:noBS
        plot3([trajIPSO.xBS(b), trajIPSO.xBS(b)], ...
              [trajIPSO.yBS(b), trajIPSO.yBS(b)], ...
              [0, trajIPSO.zBS(b)], ...
              '-', 'Color', colorIPSO, 'LineWidth', 1.5);
    end
    legHandles = [legHandles, hOptBS_IPSO];
    legLabels  = [legLabels, {'Opt BS (IPSO)'}];
end

% Start / End UAV
hStart = plot3(xUAV_S, yUAV_S, zUAV_S, 'ko', 'LineWidth', 2, 'MarkerSize', 8);
hEnd = plot3(xUAV_E, yUAV_E, zUAV_E, 'ks', 'LineWidth', 2, 'MarkerSize', 8);
legHandles = [legHandles, hStart, hEnd];
legLabels  = [legLabels, {'UAV Start', 'UAV End'}];

% Trajectories
hBaseline = plot3(resBase.xTraj, resBase.yTraj, resBase.zTraj, '--o', ...
    'Color', colorBaseline, 'LineWidth', 1.3, 'MarkerSize', 4);
legHandles = [legHandles, hBaseline];
legLabels  = [legLabels, {'Baseline'}];

hJoint = plot3(trajJoint.xTraj, trajJoint.yTraj, trajJoint.zTraj, '-o', ...
    'Color', colorJoint, 'LineWidth', 1.5, 'MarkerSize', 5);
legHandles = [legHandles, hJoint];
legLabels  = [legLabels, {'Joint PSO'}];

if exist('trajFull', 'var')
    hFull = plot3(trajFull.xTraj, trajFull.yTraj, trajFull.zTraj, '-^', ...
        'Color', colorFull, 'LineWidth', 1.8, 'MarkerSize', 5);
    legHandles = [legHandles, hFull];
    legLabels  = [legLabels, {'Full Joint (PSO)'}];
end

if exist('trajIPSO', 'var')
    hIPSO = plot3(trajIPSO.xTraj, trajIPSO.yTraj, trajIPSO.zTraj, '-d', ...
        'Color', colorIPSO, 'LineWidth', 2.0, 'MarkerSize', 6);
    legHandles = [legHandles, hIPSO];
    legLabels  = [legLabels, {'Full Joint (IPSO)'}];
end

grid on;
xlabel('x / Width (m)'); ylabel('y / Length (m)'); zlabel('z / Height (m)');
title('Trajectory Comparison');
legend(legHandles, legLabels, 'Location', 'best');
xlim([0 enWidth]); ylim([0 enLength]); zlim([0 enHeight]); view(3);

%% FIGURE 2: MinRate comparison 
figure(2); clf; hold on;
hBaseLinePlot = plot(stepAxis, resBase.stepMin, '--o', 'Color', colorBaseline, 'LineWidth', 1.3, 'MarkerSize', 4);
hJointLinePlot = plot(stepAxis, trajJoint.stepMin, '-s', 'Color', colorJoint, 'LineWidth', 1.5, 'MarkerSize', 5);

fig2Leg = [hBaseLinePlot, hJointLinePlot];
fig2Txt = {'Baseline', 'Joint PSO'};

if exist('trajFull', 'var')
    hFullLinePlot = plot(stepAxis, trajFull.stepMin, '-^', 'Color', colorFull, 'LineWidth', 1.8, 'MarkerSize', 5);
    fig2Leg = [fig2Leg, hFullLinePlot];
    fig2Txt = [fig2Txt, {'Full Joint (PSO)'}];
end

if exist('trajIPSO', 'var')
    hIPSOLinePlot = plot(stepAxis, trajIPSO.stepMin, '-d', 'Color', colorIPSO, 'LineWidth', 2.0, 'MarkerSize', 6);
    fig2Leg = [fig2Leg, hIPSOLinePlot];
    fig2Txt = [fig2Txt, {'Full Joint (IPSO)'}];
end

grid on;
xlabel('Mission step');
ylabel('Minimum achievable rate among users (bps)');
title('MinRate Comparison');
legend(fig2Leg, fig2Txt, 'Location', 'best');
xlim([1 numSteps]);
xticks(1:numSteps);

%% FIGURE 4: Per-user achievable rate
figure(4); clf; hold on;
userColors = lines(noUsers);

if exist('trajFull', 'var') && exist('trajIPSO', 'var')
    h = gobjects(2 * noUsers, 1);
    leg = cell(2 * noUsers, 1);
    for u = 1:noUsers
        h(u) = plot(stepAxis, trajFull.achRate(:,u), '--o', 'Color', userColors(u,:), 'LineWidth', 1.3, 'MarkerSize', 4);
        leg{u} = sprintf('User %d - Full PSO', u);
    end
    for u = 1:noUsers
        h(noUsers + u) = plot(stepAxis, trajIPSO.achRate(:,u), '-s', 'Color', userColors(u,:), 'LineWidth', 1.8, 'MarkerSize', 5);
        leg{noUsers + u} = sprintf('User %d - Full IPSO', u);
    end
    title(sprintf('Per-user achievable rate: Full PSO vs Full IPSO, N = %d', noUsers));
else
    h = gobjects(noUsers, 1);
    leg = cell(noUsers, 1);
    for u = 1:noUsers
        h(u) = plot(stepAxis, trajJoint.achRate(:,u), '-o', 'Color', userColors(u,:), 'LineWidth', 1.5, 'MarkerSize', 5);
        leg{u} = sprintf('User %d - Joint PSO', u);
    end
    title(sprintf('Per-user achievable rate: Joint PSO, N = %d', noUsers));
end
grid on;
xlabel('Mission step'); ylabel('Achievable rate (bps)');
legend(h, leg, 'Location', 'best');
xlim([1 numSteps]); xticks(1:numSteps);

%% FIGURE 5: UAV transmit power comparison 
figure(5); clf; hold on;
ptJoint_dBm = 10 * log10(trajJoint.pt / 1e-3);
pJoint = plot(stepAxis, ptJoint_dBm, '-s', 'Color', colorJoint, 'LineWidth', 1.5, 'MarkerSize', 5);
fig5Leg = [pJoint];
fig5Txt = {'Joint PSO'};

if exist('trajFull', 'var')
    ptFull_dBm  = 10 * log10(trajFull.pt / 1e-3);
    pFull = plot(stepAxis, ptFull_dBm, '-^', 'Color', colorFull, 'LineWidth', 1.8, 'MarkerSize', 5);
    fig5Leg = [fig5Leg, pFull];
    fig5Txt = [fig5Txt, {'Full Joint (PSO)'}];
end
if exist('trajIPSO', 'var')
    ptIPSO_dBm  = 10 * log10(trajIPSO.pt / 1e-3);
    pIPSO = plot(stepAxis, ptIPSO_dBm, '-d', 'Color', colorIPSO, 'LineWidth', 2.0, 'MarkerSize', 6);
    fig5Leg = [fig5Leg, pIPSO];
    fig5Txt = [fig5Txt, {'Full Joint (IPSO)'}];
end

grid on;
xlabel('Mission step'); ylabel('UAV transmit power (dBm)');
title('UAV Transmit Power');
legend(fig5Leg, fig5Txt, 'Location', 'best');
xlim([1 numSteps]); xticks(1:numSteps);

%% FIGURE 6: Convergence comparison
figure(6); clf; hold on;
pConvJoint = plot(0:optsJoint.maxIter, trajJoint.bestHistory, '-s', 'Color', colorJoint, 'LineWidth', 1.2, 'MarkerSize', 4);
fig6Leg = [pConvJoint];
fig6Txt = {'Joint PSO'};

if exist('trajFull', 'var')
    pConvFull = plot(0:optsFull.maxIter, trajFull.bestHistory, '-^', 'Color', colorFull, 'LineWidth', 1.3, 'MarkerSize', 4);
    fig6Leg = [fig6Leg, pConvFull];
    fig6Txt = [fig6Txt, {'Full Joint (PSO)'}];
end
if exist('trajIPSO', 'var')
    pConvIPSO = plot(0:optsIPSO.maxIter, trajIPSO.bestHistory, '-d', 'Color', colorIPSO, 'LineWidth', 1.5, 'MarkerSize', 4);
    fig6Leg = [fig6Leg, pConvIPSO];
    fig6Txt = [fig6Txt, {'Full Joint (IPSO)'}];
end

grid on;
xlabel('Iteration'); ylabel('Best fitness (bps)');
title('Convergence');
legend(fig6Leg, fig6Txt, 'Location', 'best');
xlim([0 optsJoint.maxIter]);

% Local helper: fairness metrics for per-user rate
function printFairnessMetric(name, rateFit)
    noUsersLocal = size(rateFit, 2);
    jainStep = (sum(rateFit, 2).^2) ./ (noUsersLocal * sum(rateFit.^2, 2) + eps);
    gapRelStep = (max(rateFit, [], 2) - min(rateFit, [], 2)) ./ (mean(rateFit, 2) + eps);

    fprintf('%-12s | Jain mean %.6f | rel gap mean %.6f | rel gap max %.6f\n', ...
        name, mean(jainStep), mean(gapRelStep), max(gapRelStep));
end
