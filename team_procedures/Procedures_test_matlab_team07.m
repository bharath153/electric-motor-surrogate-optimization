%% Run Neural Network Procedure model (batch version)

% Clear and load global model data
clc; clearvars -except procedure; close all;

global E
global unique_vals_list
global embed_center
global x_lb_base
global x_ub_base
global x_lb_target
global x_ub_target
global y_lb_base
global y_ub_base
global y_lb_target
global y_ub_target
global net_base
global net_target

% Load pretrained data
load('bnds.mat');
load('embeddingTables.mat');
load('net_base.mat');
load('net_target.mat');

%% Read Motor C dataset
input_file = 'Mot_C_red.csv';
data = readtable(input_file);

x_cols = 1:12;     % Inputs
y_cols = 13:19;    % True outputs

X = table2array(data(:, x_cols));
Y_true = table2array(data(:, y_cols));

%% Predict all at once using batch version of procedure
try
    Ys = procedure(X);
catch ME
    error("Batch procedure failed: %s", ME.message);
end

%% Save combined results
output_data = [X, Y_true, Ys];
headers = [data.Properties.VariableNames(x_cols), ...
           data.Properties.VariableNames(y_cols), ...
           {'pred_T', 'pred_TR', 'pred_m_Cu', 'pred_m_mag', ...
            'pred_cos_phi', 'pred_VM', 'pred_Temp'}];

out_tbl = array2table(output_data, 'VariableNames', headers);
writetable(out_tbl, 'output_with_ProcedureNN_batch.csv');
disp("CSV written: output_with_ProcedureNN_batch.csv");

%% Plot error histograms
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
sgtitle('Absolute Error Histograms - Procedure Neural Network Model');

timestamp = datestr(now, 'yyyy_mm_dd_HH_MM_SS');
saveas(gcf, ['histogram_ProcedureNN_batch_' timestamp '.png']);

%% Parallel plot of true vs. predicted outputs
Y_true_tbl = array2table(Y_true, 'VariableNames', labels);
Y_pred_tbl = array2table(Ys, 'VariableNames', labels);

f2 = figure;

subplot(2,1,1);
parallelplot(Y_true_tbl);
title('Parallel Plot - True Outputs');

subplot(2,1,2);
parallelplot(Y_pred_tbl);
title('Parallel Plot - Predicted Outputs');

saveas(f2, ['parallelplot_ProcedureNN_batch_' timestamp '.png']);
