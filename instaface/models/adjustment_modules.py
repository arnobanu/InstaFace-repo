"""Adjustment modules phi_rig: MLPs for pose, jaw + expression and lighting codes."""
import torch
import torch.nn as nn

class DECA_DELTA_POSE(nn.Module):
    def __init__(self, 
                 pose_dim=3,
                 mlp_hidden=64,
                 residual=False):
        
        super(DECA_DELTA_POSE, self).__init__()
        self.residual = residual  # phi(x) = x + MLP(x); False for the v1 weights

        self.pose_mlp = nn.Sequential(
            nn.Linear(pose_dim, mlp_hidden),
            nn.BatchNorm1d(mlp_hidden),
            nn.LeakyReLU(),
            nn.Linear(mlp_hidden, pose_dim)
        )

        self._initialize_weights()  # Call custom initialization


    def forward(self, pose):
        out = self.pose_mlp(pose)
        return pose + out if self.residual else out


        
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)  # Initialize weights with Xavier normal
                if m.bias is not None:
                    nn.init.zeros_(m.bias)  # Initialize bias with zeros
        if getattr(self, "residual", False):  # start as the identity map
            for mlp in [c for c in self.children() if isinstance(c, nn.Sequential)]:
                nn.init.zeros_(mlp[-1].weight); nn.init.zeros_(mlp[-1].bias)


class DECA_DELTA_EXP(nn.Module):
    def __init__(self, 
                 pose_dim=3,
                 exp_dim=50,
                 mlp_hidden=64,
                 residual=False):
        
        super(DECA_DELTA_EXP, self).__init__()
        self.residual = residual

        self.pose_mlp = nn.Sequential(
            nn.Linear(pose_dim, mlp_hidden),
            nn.BatchNorm1d(mlp_hidden),
            nn.LeakyReLU(),
            nn.Linear(mlp_hidden, pose_dim)
        )

        self.exp_mlp = nn.Sequential(
            nn.Linear(exp_dim, mlp_hidden),
            nn.BatchNorm1d(mlp_hidden),
            nn.LeakyReLU(),
            nn.Linear(mlp_hidden, exp_dim)
        )

        self._initialize_weights()  # Call custom initialization


    def forward(self, pose, exp):
        p, e = self.pose_mlp(pose), self.exp_mlp(exp)
        return (pose + p, exp + e) if self.residual else (p, e)


        
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)  # Initialize weights with Xavier normal
                if m.bias is not None:
                    nn.init.zeros_(m.bias)  # Initialize bias with zeros
        if getattr(self, "residual", False):  # start as the identity map
            for mlp in [c for c in self.children() if isinstance(c, nn.Sequential)]:
                nn.init.zeros_(mlp[-1].weight); nn.init.zeros_(mlp[-1].bias)


class DECA_DELTA_LIGHT(nn.Module):
    def __init__(self, 
                 light_dim=27,
                 mlp_hidden=64,
                 residual=False):
        
        super(DECA_DELTA_LIGHT, self).__init__()
        self.residual = residual

        self.light_mlp = nn.Sequential(
            nn.Linear(light_dim, mlp_hidden),
            nn.BatchNorm1d(mlp_hidden),
            nn.LeakyReLU(),
            nn.Linear(mlp_hidden, light_dim)
        )

        self._initialize_weights()  # Call custom initialization


    def forward(self, light):
        B, F, C = light.shape
        flat = light.reshape(B, -1)
        out = self.light_mlp(flat)
        out = flat + out if self.residual else out
        return out.view(B, F, C)


    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)  # Initialize weights with Xavier normal
                if m.bias is not None:
                    nn.init.zeros_(m.bias)  # Initialize bias with zeros
        if getattr(self, "residual", False):  # start as the identity map
            for mlp in [c for c in self.children() if isinstance(c, nn.Sequential)]:
                nn.init.zeros_(mlp[-1].weight); nn.init.zeros_(mlp[-1].bias)


