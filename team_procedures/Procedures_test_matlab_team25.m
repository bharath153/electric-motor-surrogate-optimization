clear; clc;

% Load input + true output data
input_csv = 'Mot_C_red.csv'; % your file with inputs + true outputs
data = readmatrix(input_csv);

% Labels
input_labels = {'d_alpha','h_c','r','w_t','l_t','w_o','dxIB','gamma','Rs','hcc','np','nspp'};
output_labels = {'T','TR','m_Cu','m_mag','cos_phi','VM','Temp'};

num_samples = size(data,1);
results_pred = zeros(num_samples, length(output_labels));

% Predict with Python model
for i = 1:num_samples
    try
        vals = data(i,1:12);
        d_alpha = vals(1); h_c = vals(2); r = vals(3);
        w_t = vals(4); l_t = vals(5); w_o = vals(6);
        dxIB = vals(7); gamma = vals(8); Rs = vals(9);
        hcc = vals(10); np = vals(11); nspp = vals(12);

        pred = py.func.func(d_alpha, h_c, r, w_t, l_t, w_o, dxIB, gamma, Rs, hcc, np, nspp);
        pred = double(pred);

        results_pred(i,:) = pred;

    catch ME
        warning("Prediction failed at row %d: %s", i, ME.message);
    end
end

% Prepare full table: Inputs + True Outputs + Predicted Outputs
data_inputs = data(:,1:12);
data_true_outputs = data(:,13:19);
data_pred_outputs = results_pred;

full_data = [data_inputs data_true_outputs data_pred_outputs];

var_names = [input_labels, ...
    strcat('True_', output_labels), ...
    strcat('Pred_', output_labels)];

output_table = array2table(full_data, 'VariableNames', var_names);

% Save CSV
timestamp = datestr(now,'yyyymmdd_HHMMSS');
output_csv = sprintf('Output_from_procedure_%s.csv', timestamp);
writetable(output_table, output_csv);
fprintf("✅ Output CSV saved: %s\n", output_csv);


%%

Y_true = data_true_outputs;
Y_pred = data_pred_outputs;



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
sgtitle('Absolute Error Histograms - Extrapolation Model');

timestamp = datestr(now, 'yyyy_mm_dd_HH_MM_SS');
saveas(gcf, ['histogram_extrapolationModel_' timestamp '.png']);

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

saveas(f2, ['parallelplot_extrapolationModel_' timestamp '.png']);
disp(" Plots saved with timestamp.");
disp(" All steps completed successfully!");