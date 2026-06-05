clear; clc;

% Read the dataset
filename = 'Mot_C_red.csv'; % << change to your actual input file
data = readmatrix(filename);

% Inputs (first 12 columns)
inputs = data(:, 1:12);

% True outputs (columns 13-19)
true_outputs = data(:, 13:19);

% Preallocate for predicted outputs
num_samples = size(inputs, 1);
predicted_outputs = zeros(num_samples, 7);

% Loop through each row and call Python function
for i = 1:num_samples
    try
        preds = py.Interpolation_and_Extrapolation_Function.predict_new_sample( ...
            inputs(i,1), inputs(i,2), inputs(i,3), inputs(i,4), inputs(i,5), ...
            inputs(i,6), inputs(i,7), inputs(i,8), inputs(i,9), inputs(i,10), ...
            inputs(i,11), inputs(i,12));

        % Convert python dict to MATLAB struct
        preds_struct = struct(preds);

        % Extract in correct order
        predicted_outputs(i,:) = [ ...
            double(preds_struct.T), double(preds_struct.TR), double(preds_struct.m_Cu), ...
            double(preds_struct.m_mag), double(preds_struct.cos_phi), ...
            double(preds_struct.VM), double(preds_struct.Temp)];

    catch ME
        warning('Prediction failed at row %d: %s', i, ME.message);
        predicted_outputs(i,:) = NaN; % assign NaN if error
    end
end

%% Save combined results
full_results = [inputs, true_outputs, predicted_outputs];
timestamp = datestr(now, 'yyyymmdd_HHMMSS');
output_filename = sprintf('DeepONet_Tensorflow_full_results_%s.csv', timestamp);
writematrix(full_results, output_filename);
fprintf('✅ Output CSV saved: %s\n', output_filename);

%% Parallel plot
output_labels = {'T', 'TR', 'm_Cu', 'm_mag', 'cos_phi', 'VM', 'Temp'};
data_true_outputs = true_outputs;
data_pred_outputs = predicted_outputs;

figure;
subplot(2,1,1);
h1 = parallelplot(data_true_outputs);
title('Parallel Plot - True Outputs');
subplot(2,1,2);
h2 = parallelplot(data_pred_outputs);
title('Parallel Plot - Predicted Outputs');

% Save parallel plot image
parallel_plot_file = sprintf('ParallelPlot_DeepONet_Tensorflow_%s.png', timestamp);
saveas(gcf, parallel_plot_file);
fprintf('✅ Parallel plot saved: %s\n', parallel_plot_file);

%% Histogram of absolute errors for each variable
errors = abs(true_outputs - predicted_outputs);

figure;
for i = 1:7
    subplot(1,7,i);
    histogram(errors(:,i), 20); % 20 bins
    title(output_labels{i});
    xlabel('Absolute Error');
    ylabel('Count');
end

% Save histogram image
hist_file = sprintf('Histogram_DeepONet_Tensorflow_%s.png', timestamp);
set(gcf, 'Position', [100, 100, 1800, 300]); % wide layout
saveas(gcf, hist_file);
fprintf('✅ Histogram saved: %s\n', hist_file);

fprintf('🎉 All steps completed successfully!\n');
