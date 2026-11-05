from dataclasses import dataclass
import argparse

@dataclass
class Config:
    lr: float = 0.001
    dropout: float = 0.0
    epochs: int = 3

#cfg = Config(lr=0.01)
#print(cfg)

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--dropout", type=float, default=0.0)
args = parser.parse_args()

cfg = Config(lr=args.lr, dropout=args.dropout)
print(cfg)