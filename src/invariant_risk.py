"""
Invariant Risk Minimization (IRMv1) and Group Distributionally Robust Optimization (GroupDRO)
for Cross-Country Invariant Representation Learning in Shotgun Metagenomics.

Enforces representation Phi(x) such that the optimal classifier w = 1.0 is simultaneously
optimal across all geographic environments e in E (Europe, East Asia, North America).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class InvariantMLP(nn.Module):
    def __init__(self, in_features, hidden_dim=64):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        self.classifier = nn.Linear(32, 1, bias=False)
        
    def forward(self, x):
        phi = self.feature_extractor(x)
        logits = self.classifier(phi)
        return logits, phi

def compute_irm_penalty(logits, y):
    """
    Computes IRMv1 gradient penalty:
    || nabla_{w|w=1.0} R^e(w * Phi(x)) ||^2
    """
    scale = torch.tensor(1.0, requires_grad=True, device=logits.device)
    loss = nn.functional.binary_cross_entropy_with_logits(logits * scale, y)
    grad = torch.autograd.grad(loss, [scale], create_graph=True)[0]
    return torch.sum(grad ** 2)

class InvariantModel:
    def __init__(self, in_features, method="irm", lambda_irm=10.0, lr=1e-3, epochs=100, random_state=42):
        self.method = method.lower()
        self.lambda_irm = lambda_irm
        self.lr = lr
        self.epochs = epochs
        self.random_state = random_state
        torch.manual_seed(random_state)
        np.random.seed(random_state)
        self.model = InvariantMLP(in_features)
        
    def fit(self, X, y, environments):
        """
        X: np.ndarray (N x P)
        y: np.ndarray (N,)
        environments: list/array of country or environment IDs
        """
        device = torch.device("cpu")
        self.model.to(device)
        self.model.train()
        
        optimizer = optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        unique_envs = np.unique(environments)
        
        # Prepare environment tensors
        env_data = {}
        for env in unique_envs:
            idx = np.where(environments == env)[0]
            if len(idx) > 2:
                x_e = torch.tensor(X[idx], dtype=torch.float32, device=device)
                y_e = torch.tensor(y[idx], dtype=torch.float32, device=device).unsqueeze(1)
                env_data[env] = (x_e, y_e)
                
        # GroupDRO weights
        q = {env: 1.0 / len(env_data) for env in env_data}
        eta_q = 0.01
        
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            total_erm_loss = 0.0
            total_penalty = 0.0
            env_losses = {}
            
            for env, (x_e, y_e) in env_data.items():
                logits, _ = self.model(x_e)
                bce = nn.functional.binary_cross_entropy_with_logits(logits, y_e)
                env_losses[env] = bce
                
                if self.method == "irm":
                    penalty = compute_irm_penalty(logits, y_e)
                    total_erm_loss += bce
                    total_penalty += penalty
                    
            if self.method == "irm":
                n_envs = max(1, len(env_data))
                mean_erm = total_erm_loss / n_envs
                mean_penalty = total_penalty / n_envs
                
                # Anneal IRM penalty (standard IRM training recipe)
                penalty_weight = self.lambda_irm if epoch >= 20 else 1.0
                loss = mean_erm + penalty_weight * mean_penalty
            elif self.method == "groupdro":
                # Distributionally Robust Optimization: min-max over environments
                with torch.no_grad():
                    for env in env_data:
                        q[env] *= np.exp(eta_q * env_losses[env].item())
                    # Normalize q
                    sum_q = sum(q.values())
                    for env in q:
                        q[env] /= sum_q
                        
                loss = sum(q[env] * env_losses[env] for env in env_data)
            else: # Standard ERM
                loss = sum(env_losses.values()) / len(env_losses)
                
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            
        self.model.eval()
        return self
        
    def predict_proba(self, X):
        self.model.eval()
        with torch.no_grad():
            x_t = torch.tensor(X, dtype=torch.float32)
            logits, _ = self.model(x_t)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
        # Return 2D array [P(y=0), P(y=1)] matching scikit-learn interface
        return np.column_stack([1.0 - probs, probs])
        
    def predict(self, X, threshold=0.5):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= threshold).astype(int)
