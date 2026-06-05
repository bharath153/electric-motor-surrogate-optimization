%% Check and initialize UQLab
if exist('uq_evalModel', 'file') ~= 2
    warning(['UQLab functions not found.\n' ...
             'Please make sure UQLab is installed and on the MATLAB path.\n' ...
             'Download: https://www.uqlab.com/']);
else
    try
        uqlab;
        disp('UQLab initialized successfully.');
    catch ME
        error('UQLab could not be initialized: %s', ME.message);
    end
end

%% Read Motor C data
input_file = 'Mot_C_red.csv';
data = readtable(input_file);

% Define columns
x_cols = 1:8;    % Inputs for surrogate
y_cols = 9:15;   % True outputs

X = table2array(data(:, x_cols));
Y_true = table2array(data(:, y_cols));

% Initialize output
n = size(X, 1);
Ys = nan(n, 7);  % Predicted outputs

%% Run predictions using Procedure
for i = 1:n
    row = X(i, :);
    try
        Ys(i, :) = Extrapolation_matlab(row);  % call your model
    catch ME
        warning("Procedure failed at row %d: %s", i, ME.message);
        Ys(i, :) = NaN;
    end
end

%% Save combined results
output_data = [X, Y_true, Ys];
headers = [data.Properties.VariableNames(x_cols), ...
           data.Properties.VariableNames(y_cols), ...
           {'pred_T', 'pred_TR', 'pred_m_Cu', 'pred_m_mag', ...
            'pred_cos_phi', 'pred_VM', 'pred_Temp'}];

out_tbl = array2table(output_data, 'VariableNames', headers);
writetable(out_tbl, 'output_with_procedure_team4.csv');
disp("CSV written: output_with_UQLabModel.csv");

%% Analyze results
abs_error = abs(Y_true - Ys);
labels = {'T', 'TR', 'm_Cu', 'm_mag', 'cos_phi', 'VM', 'Temp'};

% Plot absolute error histograms
figure;
for i = 1:7
    subplot(3, 3, i);
    histogram(abs_error(:, i), 20);
    title(sprintf('Absolute Error: %s', labels{i}));
    xlabel('Absolute Error');
    ylabel('Count');
end
sgtitle('Absolute Error Histograms - UQLab Model Predictions');

timestamp = datestr(now, 'yyyy_mm_dd_HH_MM_SS');
saveas(gcf, ['histogram_UQLab_' timestamp '.png']);

%% Parallel plots of true vs predicted
Y_true_tbl = array2table(Y_true, 'VariableNames', labels);
Y_pred_tbl = array2table(Ys, 'VariableNames', labels);

f2 = figure;
subplot(2,1,1);
parallelplot(Y_true_tbl);
title('Parallel Plot - True Outputs');

subplot(2,1,2);
parallelplot(Y_pred_tbl);
title('Parallel Plot - Predicted Outputs');

saveas(f2, ['parallelplot_UQLab_' timestamp '.png']);
