clear all;
clc

pyenv('Version', 'C:\Users\WIN_10\AppData\Local\Programs\Python\Python312\python.exe'); 

% Read CSV
input_file = 'Mot_C_red.csv';  % your input file
data = readtable(input_file);

% Define columns
x_cols = 1:12;    % inputs for surrogate
y_cols = 13:19;   % outputs

X = table2array(data(:, x_cols));
Y = table2array(data(:, y_cols));

% Load surrogate.py 
if count(py.sys.path, pwd) == 0
    insert(py.sys.path, int32(0), pwd);
end
surrogate = py.importlib.import_module('evaluate_model');

% Predict with surrogate 
n = size(X, 1);
Ys = nan(n, 7);  % predicted outputs
for i = 1:n
    row = X(i, :);
    try
        row_py = py.numpy.array(single(row), pyargs('dtype', 'float32'));  % ✅ FORCE float32
        out = surrogate.evaluate(row_py);  % ✅ correct function call
        out_vec = double(py.array.array('d', py.numpy.nditer(out)));
        Ys(i, :) = out_vec;
    catch ME
        warning("Surrogate failed at row %d: %s", i, ME.message);
        Ys(i, :) = NaN;
    end
end


% Write output CSV
output_data = [X, Y, Ys];
headers = [data.Properties.VariableNames(x_cols), ...
           data.Properties.VariableNames(y_cols), ...
           {'pred_T', 'pred_TR', 'pred_m_Cu', 'pred_m_mag', 'pred_cos_phi', 'pred_VM', 'pred_Temp'}];


out_tbl = array2table(output_data, 'VariableNames', headers);
writetable(out_tbl, 'output_with_surrogate_matlab.csv');
disp(" CSV written from MATLAB.");
% %%
% % Read true values
% truedata = readtable('Mot_C_red.csv');
% Y_true = table2array(truedata(:, {'T','TR','m_Cu','m_mag','cos_phi','VM','Temp'}));
% 
% % Read predicted values from MATLAB-based surrogate
% preddatamatlab = readtable('output_with_surrogate_matlab.csv');
% Y_pred = table2array(preddatamatlab(:, {'pred_T', 'pred_TR', 'pred_m_Cu', 'pred_m_mag', 'pred_cos_phi', 'pred_VM', 'pred_Temp'}));
% 
% 
% 
% % Compute absolute errors
% abs_error_matlab = abs(Y_true - Y_pred);
% 
% 
% % Output variable names
% labels = {'T', 'TR', 'm\_Cu', 'm\_mag', 'cos\_phi', 'VM', 'Temp'};
% 
% % Plot histograms of absolute error for MATLAB-based surrogate
% figure;
% for i = 1:7
%     subplot(3, 3, i);
%     histogram(abs_error_matlab(:, i), 20);
%     title(sprintf('MATLAB Surrogate: %s', labels{i}));
%     xlabel('Absolute Error');
%     ylabel('Count');
% end
% sgtitle('Absolute Error Histograms - MATLAB Surrogate');
% %%
% % Define output labels
% labels = {'Torque', 'TorqueRipple', 'M_Cu', 'M_Mag', 'Cos_phi', 'VM', 'Temp'};
% 
% % Convert arrays to tables with labels
% Y_true_tbl = array2table(Y_true, 'VariableNames', labels);
% Y_pred_tbl = array2table(Y_pred, 'VariableNames', labels);
% 
% % Plot with labels
% figure;
% 
% subplot(2,1,1);
% parallelplot(Y_true_tbl);
% title('Parallel Plot - True Outputs');
% 
% subplot(2,1,2);
% parallelplot(Y_pred_tbl);
% title('Parallel Plot - Predicted Outputs');
% %%
% timestamp = datestr(now, 'yyyy_mm_dd_HH_MM_SS');
% 
% % Save histogram
% saveas(gcf, ['histogram_' timestamp '.png']);
% 
% % Create and save parallel plot
% f2 = figure;
% subplot(2,1,1);
% parallelplot(Y_true_tbl);
% title('Parallel Plot - True Outputs');
% 
% subplot(2,1,2);
% parallelplot(Y_pred_tbl);
% title('Parallel Plot - Predicted Outputs');
% 
% saveas(f2, ['parallelplot_' timestamp '.png']);



