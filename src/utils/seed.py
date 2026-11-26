"""Semillas para reproducibilidad."""
import lightning as L

def set_seed(seed: int) -> int:    
    return L.seed_everything(seed, workers=True, verbose=False)