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

        % Grid search + Random local search around current tau
        tauGrid = linspace(tauMin, tauMax, nSamples);

        for s = 1:nSamples
            tauVal = tauGrid(s);

            pTest = p;
            pTest(idxTau) = tauVal;

            [fitTest, resTest] = evaluateTrajectory_JointBS_SWIPT_clean_V9(pTest, sim);

            testRates = resTest.achRate(t, :);
            testStepMin = min(testRates);

            % Priority 1: Increase overall fitness
            % Priority 2: Increase step min-rate
            if fitTest > bestLocalFit * (1 + 1e-10) || (abs(fitTest - bestLocalFit) <= 1e-8 && testStepMin > bestLocalStepMin)
                bestLocalFit = fitTest;
                bestLocalStepMin = testStepMin;
                bestLocalP = pTest;
                bestLocalRes = resTest;
            end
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
