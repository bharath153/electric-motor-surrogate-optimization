% ---------------------------------------------------------
% MATLAB + Python batch surrogate prediction
% Works with Final_script_CORRECTED.py
% ---------------------------------------------------------

% Step 1: Prepare your input dataset
input_file = 'Mot_C_red.csv';                 % <<< your file with inputs + true outputs
batch_file = '19.csv';                         % Python expects this name
output_file = 'output_with_predictions.csv';   % your final file

data = readtable(input_file);
%  NEW: Rename true output columns to match Python expectations
true_output_cols = {'T','TR','m_mag','m_Cu','cos_phi','VM','Temp'};
true_output_cols_new = strcat(true_output_cols, '_true');
data.Properties.VariableNames(13:19) = true_output_cols_new;
expected_names = {'d_alpha','h_c','r','w_t','l_t','w_o','dxIB','gamma','Rs','Ls','np','nspp'};
data.Properties.VariableNames(1:12) = expected_names;

% Save input data to 19.csv for Python script
writetable(data, batch_file);
disp(" Input data written to 19.csv for Python.");

% Step 2: Call your Python batch prediction script
[status, cmdout] = system('python Final_script_CORRECTED.py');
if status ~= 0
    error("Python script failed: %s", cmdout);
end
disp(" Python batch prediction completed.");

% Step 3: Read back Python output and append to input
predicted_data = readtable('new_data_with_all_predictions.csv');

% Save to final output file
writetable(predicted_data, output_file);
disp(" Final output with predictions saved.");

%% ---------------------------------------------------------
% Save results + plots for new PyTorch surrogate model
% ---------------------------------------------------------

% Define column names
input_cols = {'d_alpha','h_c','r','w_t','l_t','w_o','dxIB','gamma','Rs','Ls','np','nspp'};
true_cols = {'T_true','TR_true','m_mag_true','m_Cu_true','cos_phi_true','VM_true','Temp_true'};
pred_cols = {'Pred_T','Pred_TR','Pred_m_mag','Pred_m_Cu','Pred_cos_phi','Pred_VM','Pred_Temp'};
%%
% Combine all into output table
X = table2array(predicted_data(:, 1:12));
Y_true = table2array(predicted_data(:, 13:19));
Y_pred = table2array(predicted_data(:, 21:27));

output_data = [X, Y_true, Y_pred];
headers = [input_cols, true_cols, pred_cols];

out_tbl = array2table(output_data, 'VariableNames', headers);
writetable(out_tbl, 'output_with_SurrogateModel.csv');
disp(" CSV written: output_with_SurrogateModel.csv");

%% Plot absolute error histograms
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
sgtitle('Absolute Error Histograms - PyTorch Surrogate Model');

% Save with timestamp
timestamp = datestr(now, 'yyyy_mm_dd_HH_MM_SS');
saveas(gcf, ['histogram_SurrogateModel_' timestamp '.png']);

%% Parallel plots of true vs. predicted outputs
Y_true_tbl = array2table(Y_true, 'VariableNames', labels);
Y_pred_tbl = array2table(Y_pred, 'VariableNames', labels);

f2 = figure;
subplot(2,1,1);
parallelplot(Y_true_tbl);
title('Parallel Plot - True Outputs');

subplot(2,1,2);
parallelplot(Y_pred_tbl);
title('Parallel Plot - Predicted Outputs');

saveas(f2, ['parallelplot_SurrogateModel_' timestamp '.png']);
disp(" Plots saved with timestamp.");
