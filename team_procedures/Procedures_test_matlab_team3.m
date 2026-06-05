% Load Motor C data
input_file = 'Mot_C_red.csv';
data = readtable(input_file);

% Define input and output columns
x_cols = 1:12;    % Inputs for surrogate
y_cols = 13:19;   % Outputs

X = table2array(data(:, x_cols));
Y_true = table2array(data(:, y_cols));

% Initialize predicted outputs
n = size(X, 1);
Ys = nan(n, 7);  % Predicted outputs

% Loop through each data row and predict using CADLab
for i = 1:n
    row = X(i, :);
    try
        [Y_T, Y_TR, Y_MCu, Y_MMag, Y_CosPhi, Y_VM, Y_Temp] = CADLab(...
            row(1), row(2), row(3), row(4), row(5), row(6), ...
            row(7), row(8), row(9), row(10), row(11), row(12));
        Ys(i, :) = [Y_T, Y_TR, Y_MCu, Y_MMag, Y_CosPhi, Y_VM, Y_Temp];
    catch ME
        warning("CADLab failed at row %d: %s", i, ME.message);
        Ys(i, :) = NaN;
    end
end

% Combine input, true output, and predicted output data
output_data = [X, Y_true, Ys];
headers = [data.Properties.VariableNames(x_cols), ...
           data.Properties.VariableNames(y_cols), ...
           {'pred_T', 'pred_TR', 'pred_m_Cu', 'pred_m_mag', ...
            'pred_cos_phi', 'pred_VM', 'pred_Temp'}];

% Write output to CSV
out_tbl = array2table(output_data, 'VariableNames', headers);
writetable(out_tbl, 'output_with_CADLab.csv');
disp("CSV written: output_with_CADLab.csv");

% Compute absolute errors
abs_error = abs(Y_true - Ys);

% Define output variable labels
labels = {'T', 'TR', 'm_Cu', 'm_mag', 'cos_phi', 'VM', 'Temp'};
%%
% Plot histograms of absolute errors
figure;
for i = 1:7
    subplot(3, 3, i);
    histogram(abs_error(:, i), 20);
    title(sprintf('Absolute Error: %s', labels{i}));
    xlabel('Absolute Error');
    ylabel('Count');
end
sgtitle('Absolute Error Histograms - CADLab Predictions');

% Save histogram 
timestamp = datestr(now, 'yyyy_mm_dd_HH_MM_SS');
saveas(gcf, ['histogram_' timestamp '.png']);

% Create and save parallel plots
Y_true_tbl = array2table(Y_true, 'VariableNames', labels);
Y_pred_tbl = array2table(Ys, 'VariableNames', labels);

f2 = figure;
subplot(2,1,1);
parallelplot(Y_true_tbl);
title('Parallel Plot - True Outputs');

subplot(2,1,2);
parallelplot(Y_pred_tbl);
title('Parallel Plot - Predicted Outputs');

saveas(f2, ['parallelplot_' timestamp '.png']);
