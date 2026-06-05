% ---------------------------------------------------------
% MATLAB batch script to call new Python ANN model
% ---------------------------------------------------------

clc; clear; close all;

% Setup Python link
pyenv('Version', 'C:\Users\WIN_10\AppData\Local\Programs\Python\Python312\python.exe');
if count(py.sys.path, pwd) == 0
    insert(py.sys.path, int32(0), pwd);
end

% Import your Python model file (new_model.py)
model = py.importlib.import_module('Prediction');

% Read dataset
input_file = 'Mot_C_red.csv';        
data = readtable(input_file);

% Extract inputs & true outputs
X = table2array(data(:, 1:12));
Y_true = table2array(data(:, 13:19));
n = size(X,1);

% Prepare prediction storage
Y_pred = nan(n, 7);

% Loop over each row and call Python model
for i = 1:n
    row = X(i, :);
    try
        % Call Python function
        result = model.prediction_function( ...
            row(1), row(2), row(3), row(4), row(5), row(6), ...
            row(7), row(8), row(9), row(10), row(11), row(12));
        
        % Unpack 7 outputs
        result = cell(result);  % convert pytuple to cell array
        Y_pred(i,:) = cellfun(@double, result);  % convert cells to doubles
        
    catch ME
        warning("Prediction failed at row %d: %s", i, ME.message);
        Y_pred(i,:) = NaN;
    end
end

% -------------------------------
% Save consolidated results
% -------------------------------
input_cols = {'d_alpha','h_c','r','w_t','l_t','w_o','dxIB','y','Rs','Ls','np','nspp'};
true_cols = {'T_true','TR_true','m_mag_true','m_Cu_true','cos_phi_true','VM_true','Temp_true'};
pred_cols = {'Pred_T','Pred_TR','Pred_m_Cu','Pred_m_mag','Pred_cos_phi','Pred_VM','Pred_Temp'};

output_data = [X, Y_true, Y_pred];
headers = [input_cols, true_cols, pred_cols];

out_tbl = array2table(output_data, 'VariableNames', headers);
writetable(out_tbl, 'output_with_Predictionmodel.csv');
disp(" CSV written: output_with_Predictionmodel.csv");

% -------------------------------
% Plot absolute error histograms
% -------------------------------
abs_error = abs(Y_true - Y_pred);
labels = {'T', 'TR', 'm_mag', 'm_Cu', 'cos_phi', 'VM', 'Temp'};

figure;
for i = 1:7
    subplot(3, 3, i);
    histogram(abs_error(:, i), 20);
    title(sprintf('Absolute Error: %s', labels{i}));
    xlabel('Absolute Error');
    ylabel('Count');
end
sgtitle('Absolute Error Histograms - New ANN Model');

timestamp = datestr(now, 'yyyy_mm_dd_HH_MM_SS');
saveas(gcf, ['histogram_Predictionmodel_' timestamp '.png']);

% -------------------------------
% Parallel plots
% -------------------------------
Y_true_tbl = array2table(Y_true, 'VariableNames', labels);
Y_pred_tbl = array2table(Y_pred, 'VariableNames', labels);

f2 = figure;
subplot(2,1,1);
parallelplot(Y_true_tbl);
title('Parallel Plot - True Outputs');

subplot(2,1,2);
parallelplot(Y_pred_tbl);
title('Parallel Plot - Predicted Outputs');

saveas(f2, ['parallelplot_Predictionmodel_' timestamp '.png']);
disp(" Plots saved with timestamp.");
disp(" All steps completed successfully!");
