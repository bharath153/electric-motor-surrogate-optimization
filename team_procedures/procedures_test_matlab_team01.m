% === Setup ===
inputFile = 'Mot_C_red.csv';
outputFile = 'motorC_fmu_predictions_from_matlab.csv';

% Load data
data = readtable(inputFile);
X = table2array(data(:, 1:12));
Y_true = table2array(data(:, 13:19));
n = size(X, 1);

% Prepare output storage
Y_pred = NaN(n, 7);  % assuming 7 outputs

% OPTIONAL: Clear cached Python module if updated
run_fmu_mod = py.importlib.import_module('run_fmu');  % Load module
py.importlib.reload(run_fmu_mod);                           % Reload module


% === Loop through each design row ===
for i = 1:n
    try
        % Convert row to Python list
        input_py = py.list(num2cell(X(i, :)));

        % Call Python function
        result_py = run_fmu_mod.run_fmu_once(input_py);


        % Convert Python list to MATLAB row vector
        result_mat = double(py.array.array('d', result_py));

        Y_pred(i, :) = result_mat;

    catch ME
        warning("FMU failed on row %d: %s", i, ME.message);
    end
end

% === Build final table and save ===
col_pred = {'pred_T','pred_TR','pred_m_Cu','pred_m_mag','pred_cos_phi','pred_VM','pred_Temp'};
finalTable = [data array2table(Y_pred, 'VariableNames', col_pred)];
writetable(finalTable, outputFile);
disp(" FMU results saved to " + outputFile);
