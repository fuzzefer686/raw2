function [bestTau, maxMinRate, bestAchRate, alpha_ord, idxWeak2Strong, bestPt] = optimizeTau_GoldenSearch_V9(h_UAV_Users, h_UAV_BS, alpha_user, cr, tauMin, tauMax)
% Fast Golden Section Search to find optimal tau_t that maximizes min-user achievable rate at a step.

    if nargin < 5 || isempty(tauMin), tauMin = 0.01; end
    if nargin < 6 || isempty(tauMax), tauMax = 0.99; end

    phi = 0.618033988749895; % Golden ratio conjugate (sqrt(5)-1)/2
    tol = 1e-4;

    a = tauMin;
    b = tauMax;

    c = b - phi * (b - a);
    d = a + phi * (b - a);

    [fc, ~, ~, ~, ~] = evalTauRate(c, h_UAV_Users, h_UAV_BS, alpha_user, cr);
    [fd, ~, ~, ~, ~] = evalTauRate(d, h_UAV_Users, h_UAV_BS, alpha_user, cr);

    while (b - a) > tol
        if fc > fd
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            [fc, ~, ~, ~, ~] = evalTauRate(c, h_UAV_Users, h_UAV_BS, alpha_user, cr);
        else
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            [fd, ~, ~, ~, ~] = evalTauRate(d, h_UAV_Users, h_UAV_BS, alpha_user, cr);
        end
    end

    bestTau = (a + b) / 2;
    [maxMinRate, bestAchRate, alpha_ord, idxWeak2Strong, bestPt] = evalTauRate(bestTau, h_UAV_Users, h_UAV_BS, alpha_user, cr);
end

function [minRate, achRate, alpha_ord, idxWeak2Strong, pt] = evalTauRate(tau_t, h_UAV_Users, h_UAV_BS, alpha_user, cr)
    B = 1e6;
    No = -174 + 10*log10(B);
    no_pow = (10^-3) * db2pow(No);
    
    Pr = 46;
    pr = (10^-3) * db2pow(Pr);
    
    T_val = 1e-6;
    phy = 0.9;
    neta = 0.9;

    alpha_user = real(alpha_user(:)).';
    alpha_user = max(alpha_user, 1e-12);
    alpha_user = alpha_user / sum(alpha_user);

    E_h = phy * neta * pr * sum(abs(h_UAV_BS).^2) * T_val * (1 - tau_t);
    pt = E_h / (T_val * tau_t);

    h2 = abs(h_UAV_Users).^2;
    [h2_ord, idxWeak2Strong] = sort(h2, 'ascend');
    alpha_ord = alpha_user(idxWeak2Strong);

    noUsers = numel(alpha_user);
    achRate = zeros(1, noUsers);

    for u = 1:noUsers
        if u < noUsers
            interf = sum(alpha_ord(u+1:end));
        else
            interf = 0;
        end

        SINR = (pt * alpha_ord(u) * h2_ord(u)) / (no_pow + pt * interf * h2_ord(u));
        achRate(idxWeak2Strong(u)) = (tau_t / 0.5) * B * log2(1 + SINR);
    end

    minRate = min(achRate);
end
