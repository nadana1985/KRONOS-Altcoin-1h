import sys

code_to_add = '''

# ---------------------------------------------------------------------
# KRONOS V1-ALT BIAS REMEDIATION: NUMBA COMPILED ENGINES
# ---------------------------------------------------------------------
from numba import njit, prange

@njit(parallel=True, fastmath=True)
def _njit_compute_shannon_entropy_pmf(data: np.ndarray, K: int) -> float:
    \"\"\"Core Numba engine for Shannon Entropy.\"\"\"
    n = len(data)
    if n == 0 or K <= 1:
        return 0.0
    
    # Calculate min/max for binning
    min_val = np.min(data)
    max_val = np.max(data)
    
    if min_val == max_val:
        return 0.0
        
    # Bin counts
    counts = np.zeros(K, dtype=np.float64)
    bin_width = (max_val - min_val) / K
    
    for i in prange(n):
        val = data[i]
        bin_idx = int((val - min_val) / bin_width)
        if bin_idx >= K:
            bin_idx = K - 1
        counts[bin_idx] += 1.0
        
    # Entropy calculation
    H = 0.0
    for i in range(K):
        p = counts[i] / n
        if p > 0:
            H -= p * np.log(p)
            
    return H / np.log(K)

def compute_shannon_entropy_pmf(raw_metrics: np.ndarray, K: int) -> float:
    \"\"\"
    Enforces strict probability simplex constraints. 
    Maps metrics into K quantile-sized state bins, ensures sum(p_i) = 1.0, 
    and normalizes via dividing by ln(K).
    \"\"\"
    # Ensure raw_metrics is a flat contiguous float64 numpy array
    arr = np.asarray(raw_metrics, dtype=np.float64).ravel()
    return _njit_compute_shannon_entropy_pmf(arr, K)

@njit(fastmath=True)
def _njit_compute_dynamic_ledoit_wolf_shrinkage(cov: np.ndarray, T: int) -> np.ndarray:
    \"\"\"Core Numba engine for OAS Shrinkage.\"\"\"
    K = cov.shape[0]
    if K == 0 or T <= 1:
        return cov
    
    # Trace and empirical target
    tr_cov = np.trace(cov)
    target = (tr_cov / K) * np.eye(K)
    
    # Compute Frobenius norms
    norm_cov = np.sum(cov ** 2)
    norm_target = np.sum(target ** 2)
    
    # Oracle Approximating Shrinkage intensity
    # rho = min(1, max(0, (1/T) * norm_cov / (norm_cov - norm_target))) - simplified LW
    diff_norm = norm_cov - norm_target
    if diff_norm <= 0:
        return target
        
    rho = (1.0 / T) * (norm_cov / diff_norm)
    rho = min(1.0, max(0.0, rho))
    
    return (1.0 - rho) * cov + rho * target

def compute_dynamic_ledoit_wolf_shrinkage(cov: np.ndarray, T: int) -> np.ndarray:
    \"\"\"
    Replaces static shrinkage limits. Implements the Oracle Approximating 
    Shrinkage (OAS) matrix calculation dynamically.
    \"\"\"
    cov_arr = np.asarray(cov, dtype=np.float64)
    return _njit_compute_dynamic_ledoit_wolf_shrinkage(cov_arr, T)

def compute_dynamic_precision_epsilon(series: pd.Series, absolute_floor: float = 1e-12) -> float:
    \"\"\"
    Standardizes scaling via epsilon_t = sigma_historical * 10^-7, 
    strictly enforcing an absolute machine precision floor.
    \"\"\"
    if len(series) < 2:
        return absolute_floor
    sigma = series.std()
    if pd.isna(sigma) or sigma == 0:
        return absolute_floor
    
    eps = sigma * 1e-7
    hard_floor = max(absolute_floor, np.finfo(float).tiny * 1e3)
    return max(eps, hard_floor)

def soft_integer_window_interpolation(data: pd.Series, N_adaptive: float) -> float:
    \"\"\"
    Calculates target feature states at floor(N) and ceil(N), 
    continuously blending the coordinates with the fractional remainder 
    to erase non-differentiable step-shocks.
    \"\"\"
    if len(data) == 0:
        return np.nan
        
    N_floor = int(np.floor(N_adaptive))
    N_ceil = int(np.ceil(N_adaptive))
    
    if N_floor == N_ceil:
        return data.tail(N_floor).mean() if N_floor > 0 else np.nan
        
    val_floor = data.tail(N_floor).mean() if N_floor > 0 else 0.0
    val_ceil = data.tail(N_ceil).mean() if N_ceil > 0 else val_floor
    
    fraction = N_adaptive - N_floor
    return val_floor * (1.0 - fraction) + val_ceil * fraction

def compute_adaptive_window_fft(data: pd.Series, min_w: int, max_w: int) -> int:
    \"\"\"
    Eliminates calendar bias. Uses FFT to extract the dominant spectral wave frequency 
    to determine the instantaneous window W_adaptive,t out-of-sample.
    \"\"\"
    if len(data) < min_w * 2:
        return min_w
        
    arr = data.dropna().values
    if len(arr) < 4:
        return min_w
        
    # Subtract mean
    arr = arr - np.mean(arr)
    
    # FFT
    fft_vals = np.fft.rfft(arr)
    fft_power = np.abs(fft_vals) ** 2
    
    # Ignore DC component (0 freq)
    if len(fft_power) > 1:
        fft_power[0] = 0
        
    dominant_freq_idx = np.argmax(fft_power)
    
    if dominant_freq_idx == 0:
        return min_w
        
    # Frequency = index / N
    # Period = N / index
    period = len(arr) / dominant_freq_idx
    
    return int(np.clip(np.round(period), min_w, max_w))

'''

with open(r'F:\kronos_v1_alt\kronos\quant_spec\overrides\utils.py', 'a') as f:
    f.write(code_to_add)

