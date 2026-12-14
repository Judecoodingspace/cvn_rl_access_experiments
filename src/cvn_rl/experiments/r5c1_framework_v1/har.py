"""Conditional hybrid action representation; proposal reconstruction, not cap output."""
import torch
from torch import nn


def mlp(inputs, outputs, width=256):
    return nn.Sequential(nn.Linear(inputs,width), nn.ReLU(), nn.Linear(width,width), nn.ReLU(), nn.Linear(width,outputs))


class HybridRepresentation(nn.Module):
    def __init__(self, state_dim=54):
        super().__init__()
        self.raw_embedding = nn.Parameter(torch.empty(11,6).uniform_(-1,1))
        self.encoder = mlp(state_dim+6+1,4)
        self.decoder = mlp(state_dim+6+2,1)
        self.residual = mlp(state_dim+6+2,state_dim)

    @property
    def embedding(self):
        return torch.tanh(self.raw_embedding)

    def decode(self, state, action, z):
        condition = torch.cat([state,self.embedding[action],z], -1)
        return torch.sigmoid(self.decoder(condition)).squeeze(-1)

    def loss_terms(self, state, action, proposal, next_state, terminal):
        emb = self.embedding[action]
        mean, logvar = self.encoder(torch.cat([state,emb,proposal[:,None]], -1)).chunk(2,-1)
        z = mean+torch.exp(.5*logvar)*torch.randn_like(mean)
        inp = torch.cat([state,emb,z], -1)
        reconstruction = (torch.sigmoid(self.decoder(inp)).squeeze(-1)-proposal).square().mean()
        kl = .5*(mean.square()+logvar.exp()-1-logvar).sum(-1).mean()
        valid = ~terminal
        residual = (self.residual(inp)[valid]-(next_state-state)[valid]).square().sum(-1).mean() if valid.any() else inp.sum()*0
        return reconstruction, kl, residual

    def nearest(self, e, legal):
        indices = torch.as_tensor(legal, dtype=torch.long)
        distance = (self.embedding[indices]-e).square().sum(-1)
        return int(indices[distance.argmin()])
