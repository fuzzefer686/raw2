function bestOut = polishTauAllSteps_JointBS_V9(bestIn, sim, nSamples)
% Polish tau per step after PSO/IPSO for V9 (Dynamic Time Splitting).
% Keeps trajectory, BS, and alpha fixed, fine-tunes the tau block of bestParticle.

    if nargin < 3
        nSamples = 100;
    end

    p = bestIn.bestParticle;

    T = sim.numSteps;
    
    % Tau is the last T components of the particle vector
    idxTauStart = numel(p) - T + 1;

    tauMin = sim.tauMin;
    tauMax = sim.tauMax;

    if isfield(sim, 'fitnessStepMode') && strcmpi(sim.fitnessStepMode, 'all')
        fitIdx = 1:T;
    else
        fitIdx = 2:(T-1);
    end

    [fitCur, resCur] = evaluateTrajectory_JointBS_SWIPT_clean_V9(p, sim);

    fprintf('\nTau polishing (V9) started | initial fitness = %.6e\n', fitCur);

    for t = fitIdx
        idxTau = idxTauStart + t - 1;
        curTau = p(idxTau);

        curRates = resCur.achRate(t, :);
        curStepMin = min(curRates);

        bestLocalP = p;
        bestLocalFit = fitCur;
        bestLocalStepMin = curStepMin;
        bestLocalRes = resCur;

        % Fast Golden Section Search for optimal tau at step t
        % Extract channels and alpha for step t from current best result
        h_UAV_Users = sqrt(resCur.h2UserTrace(t, :));
        h_UAV_BS = sqrt(resCur.h2BSTrace(t, :));
        alpha_user = resCur.alphaTrace(t, :);

        [bestTauStep, ~, ~, ~, ~] = optimizeTau_GoldenSearch_V9(h_UAV_Users, h_UAV_BS, alpha_user, sim.cr, tauMin, tauMax);

        pTest = p;
        pTest(idxTau) = bestTauStep;

        [fitTest, resTest] = evaluateTrajectory_JointBS_SWIPT_clean_V9(pTest, sim);

        testRates = resTest.achRate(t, :);
        testStepMin = min(testRates);

        if fitTest > bestLocalFit * (1 + 1e-10) || (abs(fitTest - bestLocalFit) <= 1e-8 && testStepMin > bestLocalStepMin)
            bestLocalFit = fitTest;
            bestLocalStepMin = testStepMin;
            bestLocalP = pTest;
            bestLocalRes = resTest;
        end

        if bestLocalFit > fitCur * (1 + 1e-10)
            fprintf('Step %2d tau polished | tau %.4f -> %.4f | stepMin %.4e -> %.4e | fit %.6e -> %.6e\n', ...
                t, curTau, bestLocalP(idxTau), curStepMin, bestLocalStepMin, fitCur, bestLocalFit);

            p = bestLocalP;
            fitCur = bestLocalFit;
            resCur = bestLocalRes;
        end
    end

    [fitFinal, resFinal] = evaluateTrajectory_JointBS_SWIPT_clean_V9(p, sim);

    fprintf('Tau polishing finished | final fitness = %.6e | gain = %.6e\n', fitFinal, fitFinal - bestIn.bestFitness);

    bestOut = resFinal;
    bestOut.bestParticle = p;
    bestOut.bestFitness = fitFinal;

    if isfield(bestIn, 'bestHistory')
        bestOut.bestHistory = bestIn.bestHistory;
        bestOut.bestHistory(end) = fitFinal;
    end

    if isfield(bestIn, 'mode')
        bestOut.mode = [bestIn.mode, '-tau-polished'];
    end
    bestOut.tauPolished = true;
end
