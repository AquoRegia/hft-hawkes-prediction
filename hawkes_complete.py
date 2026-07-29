import os
import time
import pandas as pd
import numpy as np
from pathlib import Path
from multiprocessing import Process, Value, Array
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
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
    
    # ==========================================
    # INSERTED: CONTINUOUS TRADING FILTER
    # ==========================================

    #TODO: lIMIT TRADING TIMES FOR FASTER TRIALS (THAT HOPELESS LOL)


    start_time = pd.to_datetime("10:00:00").time()
    end_time = pd.to_datetime("18:00:00").time()
    df = df[(df["date"].dt.time >= start_time) & (df["date"].dt.time <= end_time)]
    # ==========================================

    df = df[(df["bidpx"] > 0) & (df["askpx"] > 0) & (df["askpx"] >= df["bidpx"])].copy()
    
    # Reset index AFTER filtering so it cleanly starts at 0, 1, 2...
    df = df.reset_index(drop=True)



    #TODO: WTH IS SCALE?? FROM THE COPIED CODE OF ORIGINAL REPORT

    scale = 1000.0 if max(df["bidpx"].max(), df["askpx"].max()) > 1000 else 1.0

    # Microprice Calculation (Imbalance-Weighted Mean)
    bid_px = df["bidpx"] / scale
    ask_px = df["askpx"] / scale
    bid_qty = df["bidqty"]
    ask_qty = df["askqty"]

    df["midprice"] = (bid_px * ask_qty + ask_px * bid_qty) / (bid_qty + ask_qty)

    df['tick_time'] = np.arange(len(df))
    df['price_change'] = df['midprice'].diff()
    df['past_sum_4'] = df['midprice'].rolling(window=4).sum()

# Future Window: Sum of (t+7, t+8, t+9, t+10)
# We take a 4-tick sum, then shift it backwards 10 rows so it aligns with 't'
    df['future_sum_4'] = df['midprice'].rolling(window=4).sum().shift(-10)
# ==========================================
    df['change_ratio'] = (df['future_sum_4'] - df['past_sum_4']) / df['past_sum_4']
  
    return df


def fit_hawkes_scipy(t0, t1, initial_guess):
    """Parameters:
    - t0: timestamp array of buy orders
    - t1: timestamp array of sell orders
    - initial_guess: The previous guess made is used to shorten prediction time in minimize()
    Uses the log likelihood accelerating strategy in "ACCELERATING MAXIMUM LIKELIHOOD ESTIMATION
        FOR HAWKES POINT PROCESSES" paper. Please see the paper for the reason why var's r, k and phi are 
        defined as such. 
    """
    eps = 1e-10 

    #order event types in a single list with tuples (time_stamp, event type)
    t_comb = []
    while i < len(t0) and j < len(t1):
        if t0[i] < t1[j]:
            t_comb.append((t0[i], 0))
            i+=1
        else:
            t_comb.append((t1[j],1))
            j+=1
    t_comb.extend((t0[x],0) for x in range(i,len(t0)))
    t_comb.extend((t1[y], 1) for y in range(j, len(t1)))  
    T = t_comb[0][0] - t_comb[-1][0]

    # Params for two intensities: two mu for base intensities, two alphas and betas for self, two for cross excitation

    def log_l0(params):
        # Optimizes parameters that affect down intensity
        mu0, _, a00, a01, _, _, b00, b01, _, _ = params
        phi0 = [0] 
        phi1 = [0]
        Q_k = 0
        h = 0
        r = 0
        prev_t = t_comb[0]
        #Small note: Phi are same across logl functions and in fpga implementation will be calculated once
        prev_state = None
        for i in len(t_comb):
            t = t_comb[i][0]
            event = t_comb[i][1]
            if prev_state == 0:
                phi0.append(np.exp(b00*(t-prev_t))*(phi0[-1]+1))
                phi1.append(np.exp(b01*(t-prev_t))*(phi1[-1]))
            if prev_state == 1:
                phi0.append(np.exp(b00*(t-prev_t))*(phi0[-1]))
                phi1.append(np.exp(b01*(t-prev_t))*(phi1[-1]+1))                
            if event == 0:
                r += np.log(mu0 + a00*phi0[-1] + a01*phi1[-1])
                h += a00/b00*(np.exp(-b00 * (T - t)) - 1) # hadi bakalım ne olcak parametreler
                prev_state = 0

            if event == 1:
                h += a01/b01*(np.exp(-b01 * (T - t[0])) - 1)  
                prev_state = 1
            prev_t = t

        Q_k = r + h
        L = Q_k - T * mu0
        return L

    def log_l1(params):
        # Optimizes parameters that affect up intensity
        _, mu1, _, _, a10, a11, _, _, b10, b11 = params
        phi0 = [0] 
        phi1 = [0]
        Q_k = 0
        h = 0
        r = 0
        prev_t = t_comb[0]
        #Small note: Phi are same across logl functions and in fpga implementation will be calculated once
        prev_state = None
        for i in len(t_comb):
            t = t_comb[i][0]
            event = t_comb[i][1]
            if prev_state == 0:
                phi0.append(np.exp(b10*(t-prev_t))*(phi0[-1]+1))
                phi1.append(np.exp(b11*(t-prev_t))*(phi1[-1]))
            if prev_state == 1:
                phi0.append(np.exp(b10*(t-prev_t))*(phi0[-1]))
                phi1.append(np.exp(b11*(t-prev_t))*(phi1[-1]+1))                
            if event == 1:
                r += np.log(mu1 + a10*phi0[-1] + a11*phi1[-1])
                h += a11/b11*(np.exp(-b11 * (T - t)) - 1) # hadi bakalım ne olcak parametreler
                prev_state = 1

            if event == 0:
                h += a10/b10*(np.exp(-b10 * (T - t[0])) - 1)  
                prev_state = 0
            prev_t = t

        Q_k = r + h
        L = Q_k - T * mu1
        return L

    # Bounds for the 10 parameters to avoid arbitrarily large and small values 
    # follows same order as unpacking
    bounds = [(1e-5, None)] * 3 + [(0.01, 50.0)] * 2
    
    # Run Optimizer using the (initial_guess)
    res0 = minimize(log_l0, initial_guess, bounds=bounds, method='Nelder-Mead')
    res1 = minimize(log_l1, initial_guess, bounds=bounds, method='Nelder-Mead')
    
    mu0, a00, a01, b00, b01 = res0.x #params for down intensity
    mu1, a10, a11, b10, b11 = res1.x #params for up inntensity
    return [[mu0, a00, a01, b00, b01],[mu1, a10, a11, b10, b11]]

def run_estimator(csv_path: Path, shared_tick, shared_params, shared_flag):
    print("[Estimator] Booting up and loading data...")
    df_full = load_and_clean_full_day(csv_path)
    window_ticks = 100
    DELTA = 0.001

    ##################
    # TODO: FIX HERE #
    ##################

    # Initialize the very first "Warm Start" guess
    # Format: [mu0, mu1, a00, a01, a10, a11, beta]
    current_guess = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.5 ])
    
    print("[Estimator] Engine running. Waiting for Predictor...")

    while True:
        current_market_tick = shared_tick.value
            
        if current_market_tick < window_ticks:
            time.sleep(0.1)
            continue
        
        #TODO: WHAT THE ACTUAL FUCK???

        # Slicing the window
        start_idx = current_market_tick - window_ticks
        df_window = df_full.iloc[start_idx:current_market_tick].copy()
        
        real_start_time = time.time()
        
        # Extract Hawkes Events
        df_window['tick_time'] = np.arange(len(df_window))
        df_window['price_change'] = df_window['midprice'].diff()

        
        stream_0 = df_window[df_window['price_change'] > DELTA]['tick_time'].values
        stream_1 = df_window[df_window['price_change'] < -DELTA]['tick_time'].values
        timestamps = [stream_0.astype(float), stream_1.astype(float)]
        
        ###########################
        #TODO: Again needs fixing #
        ###########################

        # Fit Hawkes Process
        if len(timestamps[0]) > 2 and len(timestamps[1]) > 2:
            
            # 2. Run our custom SciPy MLE using the Warm Start
            mu_calc, alpha_calc, beta_calc = fit_hawkes_scipy(
                t0=timestamps[0], 
                t1=timestamps[1], 
                initial_guess=current_guess
            )
            

            # 3. UPDATE THE WARM START for the next loop
            current_guess = np.array([
                mu_calc[0], mu_calc[1], 
                alpha_calc[0][0], alpha_calc[0][1], 
                alpha_calc[1][0], alpha_calc[1][1], 
                beta_calc
            ])
            
            # 4. Write safely to Shared Memory Array (Including dynamic beta!)
            with shared_params.get_lock():
                shared_params[:] = [
                    mu_calc[0], mu_calc[1], 
                    alpha_calc[0][0], alpha_calc[0][1], 
                    alpha_calc[1][0], alpha_calc[1][1], 
                    beta_calc
                ]
            
            # 5. Increment the flag to notify the Predictor
            shared_flag.value += 1
            
            latency = time.time() - real_start_time
            print(f"\n[Estimator] RAM updated! Compute: {latency:.3f}s | New Beta: {beta_calc:.2f}")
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

def run_predictor(csv_path: Path, shared_tick, shared_params, shared_flag):
    print("[Predictor] Booting up and loading data...")
    df_full = load_and_clean_full_day(csv_path)
    total_ticks = len(df_full) 
    
    y_true, y_pred = [], []
    current_params = None
    last_flag = 0 
    start_tick = 100 
    DELTA = 0.001

    
    print(f"[Predictor] Starting simulation of {total_ticks} ticks...")
    SPEED_MULTIPLIER = 500.0
    MIN_SLEEP_THRESHOLD = 0.001 # 1 millisecond

    for current_tick in range(start_tick, total_ticks):
        # 1. Broadcast heartbeat instantly to RAM
        shared_tick.value = current_tick

        # 2. Check for fresh parameters via the flag
        if shared_flag.value > last_flag:
            # Lock the array briefly to copy the floats safely
            with shared_params.get_lock():
                p = shared_params[:]
             
            # Reconstruct the dictionary format including DYNAMIC BETA
            current_params = {
                "mu": [p[0], p[1]],
                "alpha": [[p[2], p[3]], [p[4], p[5]]],
                "beta": p[6] # <--- Dynamic Beta mapped from RAM
            }
            last_flag = shared_flag.value 
        
        if current_params is None:
            time.sleep(0.01)
            continue
        

        current_time = df_full['date'].iloc[current_tick]
        prev_time = df_full['date'].iloc[current_tick - 1]
        delta_seconds = (current_time - prev_time).total_seconds()
        
        if delta_seconds > 0:
            sleep_time = delta_seconds / SPEED_MULTIPLIER
            
            # Smart Sleep: Only pause the CPU if the gap is meaningful
            if sleep_time > MIN_SLEEP_THRESHOLD:
                time.sleep(sleep_time)

        # 3. Process the Tick
        price_change = df_full['price_change'].iloc[current_tick]
        if pd.isna(price_change):
            continue
            
            
        # 4. Predict
        lookback_idx = max(0, current_tick - 50)
        recent_df = df_full.iloc[lookback_idx:current_tick]
        recent_s0 = recent_df[recent_df['price_change'] > DELTA]['tick_time'].values
        recent_s1 = recent_df[recent_df['price_change'] < -DELTA]['tick_time'].values

        intensities = calculate_intensities(current_params, recent_s0, recent_s1, current_tick)
        
        # Calculate Intensity Imbalance
        imbalance = intensities[0] - intensities[1]
        CONFIDENCE_THRESHOLD = 0.6
        # 3-CLASS LOGIC (UP=0, DOWN=2, SAME=1)
        if imbalance > CONFIDENCE_THRESHOLD:
            predicted_event = 0 # UP
        elif imbalance < -CONFIDENCE_THRESHOLD:
            predicted_event = 2 # DOWN
        else:
            predicted_event = 1 # SAME

        THETA = 0.0002
        change_ratio = df_full["change_ratio"].iloc[current_tick]
        if change_ratio > THETA:
            actual_event = 0 # UP
        elif change_ratio < -THETA:
            actual_event = 2 # DOWN
        else:
            actual_event = 1 # SAME
        
        y_pred.append(predicted_event)
        y_true.append(actual_event)
        
        if len(y_true) % 500 == 0:
            print(f"[Predictor] Tick {current_tick} | Evaluated {len(y_true)} ticks...")

    # ==========================================
    # 5. FINAL EVALUATION 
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
    print("\n" + "="*50)
    print("ECONOMIC METRIC: REALIZED P&L (1-Tick Hold)")
    print("="*50)
    
    cumulative_pnl = 0.0
    total_trades = 0
    winning_trades = 0
    
    # Extract raw bid/ask arrays to calculate the cost of crossing the spread
    scale = 1000.0 if max(df_full["bidpx"].max(), df_full["askpx"].max()) > 1000 else 1.0
    ask_px = df_full['askpx'].values / scale
    bid_px = df_full['bidpx'].values / scale
    
    # Calculate P&L for every prediction made
    for i in range(len(y_pred) - 1):
        pred = y_pred[i]
        tick_idx = start_tick + i
        
        # Predict UP (0): Buy at current Ask, Sell at next Bid
        if pred == 0: 
            profit = bid_px[tick_idx + 1] - ask_px[tick_idx]
            cumulative_pnl += profit
            total_trades += 1
            if profit > 0: winning_trades += 1
            
        # Predict DOWN (2): Short at current Bid, Buy to cover at next Ask
        elif pred == 2:
            profit = bid_px[tick_idx] - ask_px[tick_idx + 1]
            cumulative_pnl += profit
            total_trades += 1
            if profit > 0: winning_trades += 1

    win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0.0
    
    print(f"Total Directional Trades Executed: {total_trades}")
    print(f"Win Rate (After Spread Costs):     {win_rate:.2f}%")
    print(f"Cumulative Gross P&L:              {cumulative_pnl:.4f} TRY")
    print("="*50 + "\n")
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
    
   # 1. Create Shared Memory Objects (RAM)
    # 'i' = integer, 'd' = double precision float
    shared_tick = Value('i', 0)  
    shared_flag = Value('i', 0)  # Acts as an update counter
    
    # Array to hold 7 parameters: [mu0, mu1, a00, a01, a10, a11, beta]
    shared_params = Array('d', [0.0] * 7) 

    # 2. Pass the memory addresses into the processes
    estimator_process = Process(target=run_estimator, args=(DATA_FILE, shared_tick, shared_params, shared_flag))
    predictor_process = Process(target=run_predictor, args=(DATA_FILE, shared_tick, shared_params, shared_flag))

    estimator_process.start()
    predictor_process.start()

    predictor_process.join() 
    estimator_process.terminate() 
    
    print("=== SIMULATION COMPLETE ===")