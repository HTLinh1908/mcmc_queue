"""Convergence checks for samples shaped (chains, draws)."""
import numpy as np


def split_rhat(chains):
    half = chains.shape[1] // 2
    parts = np.concatenate([chains[:, :half], chains[:, half:2 * half]])
    within = parts.var(axis=1, ddof=1).mean()
    between = half * parts.mean(axis=1).var(ddof=1)
    return np.sqrt(((half - 1) / half * within + between / half) / within)


def effective_sample_size(chains):
    """Autocorrelation-based ESS (Geyer's initial positive sequence)."""
    count, draws = chains.shape
    centred = chains - chains.mean(axis=1, keepdims=True)
    spectrum = np.fft.rfft(centred, n=2 * draws)
    autocov = np.fft.irfft(spectrum * np.conj(spectrum))[:, :draws].mean(axis=0) / draws
    within = autocov[0] * draws / (draws - 1)
    total_var = autocov[0] + chains.mean(axis=1).var(ddof=1)
    rho = 1 - (within - autocov) / total_var
    pairs = rho[:draws // 2 * 2].reshape(-1, 2).sum(axis=1)
    cut = np.argmax(pairs < 0) if np.any(pairs < 0) else len(pairs)
    return count * draws / max(2 * pairs[:cut].sum() - 1, 1)
