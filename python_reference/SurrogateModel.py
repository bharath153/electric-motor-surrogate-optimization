import torch
import torch.nn as nn
import numpy as np
import warnings
import joblib
import os

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", category=FutureWarning, message=".*torch.load.*weights_only=False.*")


# ---------- Model Classes ----------

class VM(nn.Module):
    def __init__(self, input_dim=8, n_units=8, n_layers=3):  
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(input_dim, n_units)])
        for _ in range(n_layers - 1):
            self.layers.append(nn.Linear(n_units, n_units))
        self.output_layer = nn.Linear(n_units, 1)
        self.activation = nn.Tanh()
        self.apply(self._init_weights)

    def forward(self, x):
        for layer in self.layers:
            x = self.activation(layer(x))
        return self.output_layer(x).view(-1, 1)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.manual_seed(42)
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

class TR(nn.Module):
    def __init__(self, input_dim=8, n_units=64, n_layers=4):  
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(input_dim, n_units)])
        for _ in range(n_layers - 1):
            self.layers.append(nn.Linear(n_units, n_units))
        self.output_layer = nn.Linear(n_units, 1)
        self.activation = nn.Tanh()
        self.apply(self._init_weights)

    def forward(self, x):
        for layer in self.layers:
            x = self.activation(layer(x))
        return self.output_layer(x).view(-1, 1)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

class ALL(nn.Module):
    def __init__(self, input_dim=8, n_units=72, n_layers=2, activation_fn=nn.Tanh):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(input_dim, n_units)])
        for _ in range(n_layers - 1):
            self.layers.append(nn.Linear(n_units, n_units))
        self.output_layer = nn.Linear(n_units, 7)
        self.activation = activation_fn()
        self.apply(self._init_weights)

    def forward(self, x):
        for layer in self.layers:
            x = self.activation(layer(x))
        return self.output_layer(x)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.manual_seed(42)
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

class EXT(nn.Module):
    def __init__(self, input_dim=12, n_units=112, n_layers=5, activation_fn=nn.Sigmoid):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(input_dim, n_units)])
        for _ in range(n_layers - 1):
            self.layers.append(nn.Linear(n_units, n_units))
        self.output_layer = nn.Linear(n_units, 7)
        self.activation = activation_fn()
        self.apply(self._init_weights)

    def forward(self, x):
        for layer in self.layers:
            x = self.activation(layer(x))
        return self.output_layer(x)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

# ---------- Procedure Function ----------

@torch.no_grad()
def Procedure(inputs: np.ndarray) -> np.ndarray:
    inputs = np.array(inputs, dtype=np.float32)
    if inputs.shape[-1] != 12:
        raise ValueError("Expected input of shape (12,), got shape {}".format(inputs.shape))

    features = inputs
    flags = inputs[8:]

    is_interp = np.allclose(flags, [225, 134, 3, 3], rtol=1e-5, atol=1e-5)
    is_extrap = np.allclose(flags, [291.3, 61.7, 4, 2], rtol=1e-5, atol=1e-5)

    if not (is_interp or is_extrap):
        raise ValueError(f"Unrecognized extrapolation flag: {flags}")

    if is_interp:
        scaler_x_path = os.path.join("Scalers", "scaler_features.pkl")
        scaler_y_path = os.path.join("Scalers", "scaler_targets.pkl")
        scaler_x = joblib.load(scaler_x_path)
        scaler_y = joblib.load(scaler_y_path)

        model_main = ALL()
        model_main_path = os.path.join("Models", "ALL_model.pth")
        model_main.load_state_dict(torch.load(model_main_path, map_location="cpu"))

        model_aux1 = TR()
        model_aux1_path = os.path.join("Models", "TR_model.pth")
        model_aux1.load_state_dict(torch.load(model_aux1_path, map_location="cpu"))

        model_aux2 = VM()
        model_aux2_path = os.path.join("Models", "VM_model.pth")
        model_aux2.load_state_dict(torch.load(model_aux2_path, map_location="cpu"))

        # Preprocess + Predict
        x_scaled = scaler_x.transform(features[:8].reshape(1, -1))
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32)

        model_main.eval()
        model_aux1.eval()
        model_aux2.eval()

        output = model_main(x_tensor)
        output[:, 1] = model_aux1(x_tensor).squeeze(1)
        output[:, 5] = model_aux2(x_tensor).squeeze(1)

        output_np = output.numpy()
        output_real = scaler_y.inverse_transform(output_np)
        return output_real

    else:  # is_extrap
        scaler_x_path = os.path.join("Scalers", "scaler_features_TRL.pkl")
        scaler_y_path = os.path.join("Scalers", "scaler_targets_TRL.pkl")
        scaler_x = joblib.load(scaler_x_path)
        scaler_y = joblib.load(scaler_y_path)

        model_ext = EXT()
        model_ext_path = os.path.join("Models", "EXT_model.pth")
        model_ext.load_state_dict(torch.load(model_ext_path, map_location="cpu"))
        model_ext.eval()

        x_scaled = scaler_x.transform(features.reshape(1, -1))
        x_tensor = torch.tensor(x_scaled, dtype=torch.float32)

        output = model_ext(x_tensor)
        output_np = output.numpy()
        output_real = scaler_y.inverse_transform(output_np)
        return output_real
