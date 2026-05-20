import json
import os
import time
import pandas as pd
import numpy as np
from pathlib import Path
from multiprocessing import Process
from sklearn.metrics import confusion_matrix, classification_report
from scipy.optimize import minimize


# ==========================================
# 1. SHARED DATA LOADER
# ==========================================
def load_and_clean_full_day(csv_path: Path) -> pd.DataFrame:
    """Loads CSV, computes Imbalance-Weighted Microprice, and extracts tick timestamps."""
    usecols = ["date", "bidpx", "askpx", "bidqty", "askqty", "volume"]
    df_raw = pd.read_csv(csv_path)
    keep = [c for c in usecols if c in df_raw.columns]
    df = df_raw[keep].copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df = df[(df["bidpx"] > 0) & (df["askpx"] > 0) & (df["askpx"] >= df["bidpx"])].copy()
    df = df.reset_index(drop=True)

    # Microprice Calculation (Imbalance-Weighted Mean)
    scale = 1000.0 if max(df["bidpx"].max(), df["askpx"].max()) > 1000 else 1.0
    bid_px = df["bidpx"] / scale
    ask_px = df["askpx"] / scale
    bid_qty = df["bidqty"]
    ask_qty = df["askqty"]
    df["midprice"] = (bid_px * ask_qty + ask_px * bid_qty) / (bid_qty + ask_qty)

    df['tick_time'] = np.arange(len(df))
    df['price_change'] = df['midprice'].diff()
    
    return df

# ==========================================
# 2. PURE PYTHON ESTIMATOR (Background Math)
# ==========================================
from scipy.optimize import minimize

def fit_hawkes_scipy(t0, t1, beta, T):
    """Custom Maximum Likelihood Estimator for a Bivariate Hawkes Process."""
    def nll(params):
        mu0, mu1, a00, a01, a10, a11 = params
        eps = 1e-10 # Prevent log(0) crashes
        
        # 1. Log-Intensity Sums
        ll0 = 0
        for t in t0:
            lam = mu0 + a00 * np.sum(np.exp(-beta * (t - t0[t0 < t]))) \
                      + a01 * np.sum(np.exp(-beta * (t - t1[t1 < t])))
            ll0 += np.log(max(lam, eps))
            
        ll1 = 0
        for t in t1:
            lam = mu1 + a11 * np.sum(np.exp(-beta * (t - t1[t1 < t]))) \
                      + a10 * np.sum(np.exp(-beta * (t - t0[t0 < t])))
            ll1 += np.log(max(lam, eps))
            
        # 2. Integral (Compensator) terms
        int_t0 = np.sum(1 - np.exp(-beta * (T - t0)))
        int_t1 = np.sum(1 - np.exp(-beta * (T - t1)))
        
        comp0 = mu0 * T + (a00 / beta) * int_t0 + (a01 / beta) * int_t1
        comp1 = mu1 * T + (a10 / beta) * int_t0 + (a11 / beta) * int_t1
        
        return (comp0 + comp1) - (ll0 + ll1)

    x0 = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    bounds = [(1e-5, None)] * 6 
    
    # Run the SciPy L-BFGS-B Optimizer
    res = minimize(nll, x0, bounds=bounds, method='L-BFGS-B')
    mu0, mu1, a00, a01, a10, a11 = res.x
    return [mu0, mu1], [[a00, a01], [a10, a11]]

def run_estimator(csv_path: Path):
    print("[Estimator] Booting up and loading data...")
    df_full = load_and_clean_full_day(csv_path)
    window_ticks = 100
    decay_setting = 3.0  
    
    print("[Estimator] Engine running. Waiting for Predictor heartbeat...")

    while True:
        try:
            with open('market_state.json', 'r') as f:
                current_market_tick = json.load(f).get("current_tick", 0)
        # Added PermissionError to catch Windows locks
        except (FileNotFoundError, json.JSONDecodeError, PermissionError):
            time.sleep(0.01)
            continue
            
        if current_market_tick < window_ticks:
            time.sleep(0.1)
            continue
            
        # Slicing the window (UNCHANGED)
        start_idx = current_market_tick - window_ticks
        df_window = df_full.iloc[start_idx:current_market_tick].copy()
        
        real_start_time = time.time()
        
        # Extract Hawkes Events (UNCHANGED)
        df_window['tick_time'] = np.arange(len(df_window))
        df_window['price_change'] = df_window['midprice'].diff()
        
        stream_0 = df_window[df_window['price_change'] > 0]['tick_time'].values
        stream_1 = df_window[df_window['price_change'] < 0]['tick_time'].values
        timestamps = [stream_0.astype(float), stream_1.astype(float)]
        
        # Fit Hawkes Process (UPDATED FOR SCIPY)
        if len(timestamps[0]) > 2 and len(timestamps[1]) > 2:
            
            # Run our custom SciPy MLE
            mu_calc, alpha_calc = fit_hawkes_scipy(
                t0=timestamps[0], 
                t1=timestamps[1], 
                beta=decay_setting, 
                T=float(window_ticks)
            )
            
            # Format the dictionary EXACTLY how the Predictor expects it
            params = {
                "alpha": alpha_calc,      
                "mu": mu_calc,          
                "beta": decay_setting
            }
            
            with open('hawkes_params_temp.json', 'w') as f:
                json.dump(params, f)
                
            # Safely navigate the Windows lock
            while True:
                try:
                    os.replace('hawkes_params_temp.json', 'hawkes_params.json')
                    break
                except PermissionError:
                    time.sleep(0.001) # Wait 1ms and try again
            
            latency = time.time() - real_start_time
            print(f"\n[Estimator] Updated Parameters injected! (Compute time: {latency:.3f}s)")
        else:
            time.sleep(0.5)

# ==========================================
# 3. THE PREDICTOR PROCESS (Live Tick Stream)
# ==========================================
def calculate_intensities(params, recent_s0, recent_s1, current_tick):
    mu = np.array(params['mu'])
    alpha = np.array(params['alpha'])
    beta = params['beta']
    intensities = np.copy(mu)
    
    for event_type, timestamps in enumerate([recent_s0, recent_s1]):
        for t_i in timestamps:
            time_diff = current_tick - t_i
            if time_diff > 0:
                intensities += alpha[:, event_type] * np.exp(-beta * time_diff)
    return intensities

def run_predictor(csv_path: Path):
    print("[Predictor] Booting up and loading data...")
    df_full = load_and_clean_full_day(csv_path)
    total_ticks = len(df_full)
    
    y_true, y_pred = [], []
    current_params, last_param_time = None, 0
    start_tick = 100
    
    print(f"[Predictor] Starting simulation of {total_ticks} ticks...")

    for current_tick in range(start_tick, total_ticks):
        # 1. Broadcast heartbeat (With Windows Lock Handling)
        with open('market_state_temp.json', 'w') as f:
            json.dump({"current_tick": current_tick}, f)
            
        # Keep trying to replace until Windows releases the lock
        while True:
            try:
                os.replace('market_state_temp.json', 'market_state.json')
                break
            except PermissionError:
                time.sleep(0.001) # Wait 1ms for Estimator to finish reading

        # 2. Check for fresh parameters
        if os.path.exists('hawkes_params.json'):
            mod_time = os.path.getmtime('hawkes_params.json')
            if mod_time > last_param_time:
                try:
                    with open('hawkes_params.json', 'r') as f:
                        current_params = json.load(f)
                    last_param_time = mod_time
                # Add PermissionError to gracefully ignore Windows locks
                except (json.JSONDecodeError, PermissionError):
                    pass
        
        if current_params is None:
            time.sleep(0.01)
            continue

        # 3. Process the Tick
        price_change = df_full['price_change'].iloc[current_tick]
        if price_change == 0 or pd.isna(price_change):
            time.sleep(0.001) # Market pacing throttle
            continue
            
        lookback_idx = max(0, current_tick - 50)
        recent_df = df_full.iloc[lookback_idx:current_tick]
        recent_s0 = recent_df[recent_df['price_change'] > 0]['tick_time'].values
        recent_s1 = recent_df[recent_df['price_change'] < 0]['tick_time'].values

        intensities = calculate_intensities(current_params, recent_s0, recent_s1, current_tick)
        
        # Calculate Intensity Imbalance
        imbalance = intensities[0] - intensities[1]
        CONFIDENCE_THRESHOLD = 0.25
        # 3-CLASS LOGIC (UP=0, DOWN=2, SAME=1)
        if imbalance > CONFIDENCE_THRESHOLD:
            predicted_event = 0 # UP
        elif imbalance < -CONFIDENCE_THRESHOLD:
            predicted_event = 2 # DOWN
        else:
            predicted_event = 1 # SAME
            
        if price_change > 0.01:
            actual_event = 0 # UP
        elif price_change < -0.01:
            actual_event = 2 # DOWN
        else:
            actual_event = 1 # SAME
        
        y_pred.append(predicted_event)
        y_true.append(actual_event)
        
        if len(y_true) % 500 == 0:
            print(f"[Predictor] Tick {current_tick} | Evaluated {len(y_true)} ticks...")

    # ==========================================
    # 5. FINAL EVALUATION (Beautifully Formatted)
    # ==========================================
    print("\n" + "="*50)
    print("FINAL MODEL EVALUATION (HAWKES PROCESS)")
    print("="*50)
    
    # Create a labeled 3x3 DataFrame for the Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    cm_df = pd.DataFrame(
        cm, 
        index=['Actual UP', 'Actual SAME', 'Actual DOWN'], 
        columns=['Pred UP', 'Pred SAME', 'Pred DOWN']
    )
    
    print("\nConfusion Matrix:")
    print("-" * 50)
    print(cm_df.to_string())
    print("-" * 50)
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=["Price UP", "Price SAME", "Price DOWN"], zero_division=0))
# ==========================================
# 4. MAIN EXECUTION
# ==========================================
if __name__ == "__main__":
    DATA_FILE = Path("AKBNK_20240806.csv") 

    # Clean up any leftover JSON files from previous test runs
    for file in ['market_state.json', 'hawkes_params.json', 'market_state_temp.json', 'hawkes_params_temp.json']:
        if os.path.exists(file):
            os.remove(file)

    print("=== STARTING QUANTITATIVE ARCHITECTURE ===")
    
    # Spin up both engines concurrently
    estimator_process = Process(target=run_estimator, args=(DATA_FILE,))
    predictor_process = Process(target=run_predictor, args=(DATA_FILE,))

    estimator_process.start()
    predictor_process.start()

    # Let the predictor finish the day, then kill the background estimator
    predictor_process.join() 
    estimator_process.terminate() 
    
    print("=== SIMULATION COMPLETE ===")