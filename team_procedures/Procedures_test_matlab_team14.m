%% Run Surrogate_model_GTR on Motor C dataset

clc; clearvars -except Surrogate_model_GTR; close all;

%% Read Motor C dataset
input_file = 'Mot_C_red.csv';
data = readtable(input_file);

% Define columns
x_cols = 1:12;     % Inputs
y_cols = 13:19;    % True outputs

X = table2array(data(:, x_cols));
Y_true = table2array(data(:, y_cols));

%% Prepare for predictions
n = size(X, 1);
Ys = nan(n, 7);  % Predicted outputs

%% Loop and predict
for i = 1:n
    row = X(i, :);
    try
        Ys(i, :) =  SurrogateModel(row);  % call your model
    catch ME
        warning("SurrogateModel failed at row %d: %s", i, ME.message);
        Ys(i, :) = NaN;
    end
end

%% Save results to CSV
output_data = [X, Y_true, Ys];
headers = [data.Properties.VariableNames(x_cols), ...
           data.Properties.VariableNames(y_cols), ...
           {'pred_T', 'pred_TR', 'pred_m_Cu', 'pred_m_mag', ...
            'pred_cos_phi', 'pred_VM', 'pred_Temp'}];

out_tbl = array2table(output_data, 'VariableNames', headers);
writetable(out_tbl, 'output_with_ SurrogateModel.csv');
disp("CSV written: output_with_ SurrogateModel.csv");

%% Plot absolute error histograms
abs_error = abs(Y_true - Ys);
labels = {'T', 'TR', 'm_Cu', 'm_mag', 'cos_phi', 'VM', 'Temp'};

figure;
for i = 1:7
    subplot(3, 3, i);
    histogram(abs_error(:, i), 20);
    title(sprintf('Absolute Error: %s', labels{i}));
    xlabel('Absolute Error');
    ylabel('Count');
end
sgtitle('Absolute Error Histograms - Surrogate  Model');

timestamp = datestr(now, 'yyyy_mm_dd_HH_MM_SS');
saveas(gcf, ['histogram_ SurrogateModel_' timestamp '.png']);

%% Parallel plots of true vs. predicted outputs
Y_true_tbl = array2table(Y_true, 'VariableNames', labels);
Y_pred_tbl = array2table(Ys, 'VariableNames', labels);

f2 = figure;
subplot(2,1,1);
parallelplot(Y_true_tbl);
title('Parallel Plot - True Outputs');

subplot(2,1,2);
parallelplot(Y_pred_tbl);
title('Parallel Plot - Predicted Outputs');

saveas(f2, ['parallelplot_ SurrogateModel_' timestamp '.png']);
