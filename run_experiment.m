function run_experiment(relativeScript)
%RUN_EXPERIMENT Configure the project and run one script below scripts/.
%   Example:
%       run_experiment('main/maincodeV4_BSOnly_Baseline.m')
%       run_experiment('main/maincodev8nUser.m')
%       run_experiment('benchmarks/compareFA.m')

    if nargin < 1 || isempty(relativeScript)
        error(['Provide a path relative to scripts/, for example: ', ...
               'run_experiment(''main/maincodeV4_BSOnly_Baseline.m'').']);
    end

    relativeScript = char(relativeScript);
    normalizedRelative = strrep(relativeScript, '\', filesep);
    pathParts = strsplit(normalizedRelative, filesep);

    if startsWith(normalizedRelative, filesep) || any(strcmp(pathParts, '..'))
        error('Provide a relative path located below the scripts folder.');
    end

    projectRoot = setup_project();
    targetScript = fullfile(projectRoot, 'scripts', normalizedRelative);

    if exist(targetScript, 'file') ~= 2
        error('Experiment script not found: %s', targetScript);
    end

    fprintf('Running experiment:\n  %s\n', targetScript);
    run(targetScript);
end
