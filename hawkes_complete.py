import time
import json
import pandas as pd
import numpy as np
import math as m
from pathlib import Path
from multiprocessing import Process, Value, Array, Queue
from sklearn.metrics import confusion_matrix, classification_report
from scipy.optimize import minimize

# Bu koda sormuşlar senin neren eğri, kod da cevaplamış, benim nerem doğru ki...
# Kodu silip çöpe basmama ramak kaldı :D

#Extracting and formatting data from the csv files

def load_and_clean_full_day(csv_path: Path) -> pd.DataFrame:
    """Loads CSV, computes Imbalance-Weighted Microprice, and extracts tick timestamps."""
    usecols = ["date", "bidpx", "askpx", "bidqty", "askqty", "volume"]
    df_raw = pd.read_csv(csv_path)
    keep = [c for c in usecols if c in df_raw.columns]
    df = df_raw[keep].copy()

    required = ["date", "bidpx", "askpx", "bidqty", "askqty", "volume"]

    ##### önerilen kontroller
    missing = set(required) - set(df_raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    numeric = ["bidpx", "askpx", "bidqty", "askqty", "volume"]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")

    invalid = (
        df[numeric].isna().any(axis=1)
        | ~np.isfinite(df[numeric]).all(axis=1)
        | ((df["bidqty"] + df["askqty"]) <= 0)
    )

    print(f"Dropping {invalid.sum()} invalid rows")
    df = df.loc[~invalid].copy()

    #####

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    #TODO: lIMIT TRADING TIMES FOR FASTER TRIALS (not urgent)

    #limit the simulation to logical trading hours

    start_time = pd.to_datetime("10:00:00").time()
    end_time = pd.to_datetime("18:00:00").time()
    df = df[(df["date"].dt.time >= start_time) & (df["date"].dt.time <= end_time)]

    #Filter out weird rows of data that may appear?

    df = df[(df["bidpx"] > 0) & (df["askpx"] > 0) & (df["askpx"] >= df["bidpx"])].copy()

    # creating a column for clean second.microsecond timestamps to be used in MLLE
    anchor_10am = df["date"].dt.normalize() + pd.Timedelta(hours=10)
    df["sec_t"] = (df["date"] - anchor_10am).dt.total_seconds()
    
    # Reset index AFTER filtering so it cleanly starts at 0, 1, 2...
    df = df.reset_index(drop=True)

    scale = 1000.0 #2024 ağustosta hisse fiyatı 58-59 civarı olduğu için hardcoded yazdım

    # Microprice Calculation (Imbalance-Weighted Mean)
    bid_px = df["bidpx"] / scale
    ask_px = df["askpx"] / scale
    bid_qty = df["bidqty"]
    ask_qty = df["askqty"]

    df["midprice"] = (bid_px * ask_qty + ask_px * bid_qty) / (bid_qty + ask_qty)
    df['price_change'] = df['midprice'].diff()

    #Used to label all rows (not point events yet and i am unsure if this has actual functionality rn - need to investigate)
    # df['tick_time'] = np.arange(len(df)) - yeah wth is this -

    #The actual definition for midprice requested
    df['past_sum_4'] = df['midprice'].rolling(window=4).sum()
    # Future Window: Sum of (t+7, t+8, t+9, t+10)
    # We take a 4-tick sum, then shift it backwards 10 rows so it aligns with 't'
    df['future_sum_4'] = df['midprice'].rolling(window=4).sum().shift(-10)
    df['change_ratio'] = (df['future_sum_4'] - df['past_sum_4']) / df['past_sum_4']
    df = df.dropna(subset=["change_ratio"])
    df = df.reset_index(drop=True)
    df['mp_change'] = df["change_ratio"].diff()
    return df #all checks done ig?


def fit_hawkes_scipy(t0, t1, initial_guess):
    """Parameters:
    - t0: timestamp array of buy orders
    - t1: timestamp array of sell orders
    - initial_guess: The previous guess made is used to shorten prediction time in minimize()
    Uses the log likelihood accelerating strategy in "ACCELERATING MAXIMUM LIKELIHOOD ESTIMATION
        FOR HAWKES POINT PROCESSES" paper. Please see the paper for the reason why var's r, k and phi are 
        defined as such. 
    """

    # order event types in a single list with tuples (time_stamp, event type)
    t_comb = []
    i = 0
    j = 0
    while i < len(t0) and j < len(t1):
        if t0[i] < t1[j]:
            t_comb.append((t0[i], 0))
            i+=1
        else:
            t_comb.append((t1[j],1))
            j+=1
    t_comb.extend((t0[x],0) for x in range(i,len(t0)))
    t_comb.extend((t1[y], 1) for y in range(j, len(t1)))  
    T = t_comb[-1][0]
    # Params for two intensities: two mu for base intensities, two alphas and betas for self, two for cross excitation

    def log_l0(params):
        # Optimizes parameters that affect down intensity
        mu0, a00, a01, b00, b01 = params

        # Nelder Mead boundları takmıyosa niye argüman alıyor ya bu ne T^T
        if mu0 < 1e-5 or a00 < 1e-5 or a01 < 1e-5 or b00 < 0.01 or b01 < 0.01:
            return 1e12  

        if mu0 > 20.0 or b00 > 20000.0 or b01 > 20000.0 or a00 > 20.0 or a01 > 20.0:
            return 1e12
        
        phi0 = 0 
        phi1 = 0
        Q_k = 0
        h = 0
        r = 0
        prev_t = t_comb[0][0]
        log_guard = m.e ** (-10)
        #Small note: Phi are same across logl functions and in fpga implementation will be calculated once
        prev_state = None
        for i in range(len(t_comb)):
            t = t_comb[i][0]
            event = t_comb[i][1]
            if prev_state == 0:
                phi0 = np.exp(-b00*(t-prev_t))*(phi0+1)
                phi1 = np.exp(-b01*(t-prev_t))*(phi1)
            if prev_state == 1:
                phi0 = np.exp(-b00*(t-prev_t))*(phi0)
                phi1 = np.exp(-b01*(t-prev_t))*(phi1+1)                
            if event == 0:
                lam0 = mu0 + a00*phi0 + a01*phi1
                r += np.log(max(lam0, log_guard))
                h += a00/b00*(np.exp(-b00 * (T - t)) - 1) # hadi bakalım ne olcak parametreler
                prev_state = 0

            if event == 1:
                h += a01/b01*(np.exp(-b01 * (T - t)) - 1)  
                prev_state = 1
            prev_t = t

        Q_k = r + h
        L = Q_k - (t_comb[-1][0] - t_comb[0][0]) * mu0
        return -L

    def log_l1(params):
        # Optimizes parameters that affect up intensity
        mu1, a10, a11, b10, b11 = params

        if mu1 < 1e-5 or a10 < 1e-5 or a11 < 1e-5 or b10 < 0.01 or b11 < 0.01:
            return 1e12  

        if mu1 > 20.0 or b10 > 20000.0 or b11 > 20000.0 or a10 > 20.0 or a11 > 20.0:
            return 1e12
        
        phi0 = 0
        phi1 = 0
        Q_k = 0
        h = 0
        r = 0
        prev_t = t_comb[0][0]
        log_guard = m.e ** (-10)
        prev_state = None
        for i in range(len(t_comb)):
            t = t_comb[i][0]
            event = t_comb[i][1]
            if prev_state == 0:
                phi0 = np.exp(-b10*(t-prev_t))*(phi0+1)
                phi1 = np.exp(-b11*(t-prev_t))*(phi1)
            if prev_state == 1:
                phi0 = np.exp(-b10*(t-prev_t))*(phi0)
                phi1 = np.exp(-b11*(t-prev_t))*(phi1+1)

            if event == 1:
                lam1 = mu1 + a10*phi0 + a11*phi1
                r += np.log(max(lam1, log_guard))
                h += a11/b11*(np.exp(-b11 * (T - t)) - 1) # hadi bakalım ne olcak parametreler
                prev_state = 1

            if event == 0:
                h += a10/b10*(np.exp(-b10 * (T - t)) - 1)  
                prev_state = 0
            prev_t = t

        Q_k = r + h
        L = Q_k - (t_comb[-1][0] - t_comb[0][0]) * mu1
        return -L

    # Bounds for the 5 parameters to avoid arbitrarily large and small values 
    # follows same order as unpacking
    bounds = [(1e-5, 20)] * 3 + [(0.01, 20000.0)] * 2
    
    # Run Optimizer using the (initial_guess)
    res0 = minimize(log_l0, initial_guess[0], bounds=bounds, method='Nelder-Mead')
    res1 = minimize(log_l1, initial_guess[1], bounds=bounds, method='Nelder-Mead')
    
    mu0, a00, a01, b00, b01 = res0.x #params for down intensity
    mu1, a10, a11, b10, b11 = res1.x #params for up inntensity
    return [mu0, a00, a01, b00, b01],[mu1, a10, a11, b10, b11]

# The process responsible for MLLE

def run_estimator(csv_path: Path, shared_tick, shared_params, shared_flag, param_file):
    print("[Estimator] Booting up and loading data...")
    df_full = load_and_clean_full_day(csv_path)
    DELTA = 0.01 # This is something to think about tbh

    # Initialize the very first "Warm Start" guess to pass into optimizer
    # Format: [mu0, a00, a01, b00, b01, mu1, a10, a11, b10, b11]
    current_guess = np.array([[0.1, 0.1, 0.1, 0.5, 0.5], [0.1, 0.1, 0.1, 0.5, 0.5]]) #pure guesswork right now
    ts0 = []
    ts1 = []
    print("[Estimator] Engine running. Waiting for Predictor...")

    while True:
        current_market_tick = shared_tick.value

        # extracting up and down events and building queues 

        if current_market_tick > 1:
            p_change = df_full["price_change"].iloc[current_market_tick]

            if p_change > DELTA:
                ts1.append(df_full["sec_t"].iloc[current_market_tick])
                if len(ts1) > 50:
                    ts1.pop(0)
            if p_change < - DELTA:
                ts0.append(df_full["sec_t"].iloc[current_market_tick])
                if len(ts0) > 50:
                    ts0.pop(0)
        
        real_start_time = time.time()
    
        if len(ts0) > 10 and len(ts1) > 10:
            # Run MLLE using the previous parameters as initial_guess
            param0, param1 = fit_hawkes_scipy(t0=ts0, t1=ts1, initial_guess=current_guess) 

            # Updates initial_guess for the next loop
            current_guess = np.array([param0, param1])
            
            # Write to shared mem array
            with shared_params.get_lock():
                shared_params[:] = [*param0, *param1]                
            
            # Increment the flag to notify the predictor that new parameters have arrived
            shared_flag.value += 1

            # Log the values
            if shared_flag.value == 50:
                payload = {
                    "parameters": {
                        "mu": [float(param0[0]), float(param1[0])],
                        "alpha": [
                            [float(x) for x in param0[1:3]], 
                            [float(x) for x in param1[1:3]]
                        ],
                        "beta": [
                            [float(x) for x in param0[3:]], 
                            [float(x) for x in param1[3:]]
                        ],
                        "a/b": [
                            float(param0[1]) / float(param0[3]), 
                            float(param0[2]) / float(param0[4]), 
                            float(param1[1]) / float(param1[3]), 
                            float(param1[2]) / float(param1[4])
                        ]
                    }
                }
                
                with open(param_file, "a") as f:
                    f.write(json.dumps(payload) + "\n")
                    print("Dumped parameters to .json file")

                shared_flag.value = 0
            
            latency = time.time() - real_start_time
            print(f"\n[Estimator] RAM updated! Compute: {latency:.3f}")

def calculate_intensities(params, t0, t1, cur_t):

    # calculates the up/down intensities from the recent event timestamps and the current timestamp
    # t0: past down events
    # t1: past up events
    # cur_t: current time in market

    mu0, a00, a01, b00, b01, mu1, a10, a11, b10, b11 = params

    # order event types in a single list with tuples (time_stamp, event type)
    lam_up = mu1
    lam_down = mu0

    for t in t0:
        lam_up += a10 * np.exp(-b10 * (cur_t - t))
        lam_down += a00 * np.exp(-b00 * (cur_t - t))
    for t in t1:
        lam_up += a11 * np.exp(-b11 * (cur_t - t))
        lam_down += a01 * np.exp(-b01 * (cur_t - t))
    
    return lam_down, lam_up

# The process that makes the predictions using parameters from estimator process

def run_predictor(csv_path: Path, shared_tick, shared_params, shared_flag, int_file):
    print("[Predictor] Booting up and loading data...")
    df_full = load_and_clean_full_day(csv_path)
    total_ticks = len(df_full) 
    
    y_true, y_pred = [], []
    params = None
    last_flag = 0 
    DELTA = 0.01

    print(f"[Predictor] Starting simulation of {total_ticks} ticks...")

    # This sleeping mechanism is built so that it throthles the processing of market ticks
    # and simulates uneven arrival times as close as possible. Note that slowing down excessively gives 
    # too much time for estimator to run. On FPGA, I don't believe MLE can happen in much reasonable speeds.

    SPEED_MULTIPLIER = 100.0
    #MIN_SLEEP_THRESHOLD = 0.001 # 1 millisecond
    
    ts1 = []
    ts0 = []

    for current_tick in range(1, total_ticks):
        # Broadcast current market tick that is being simulated into estimator
        shared_tick.value = current_tick

        # Check for fresh parameters via the flag esitimator shares
        if shared_flag.value != last_flag:
            with shared_params.get_lock():
                params = shared_params[:]
             
            last_flag = shared_flag.value 
        

        # simulation speed stuff
        current_time = df_full['sec_t'].iloc[current_tick]
        prev_time = df_full['sec_t'].iloc[current_tick - 1]
        delta_seconds = current_time - prev_time
        
        if delta_seconds > 0:
            sleep_time = delta_seconds / SPEED_MULTIPLIER
            time.sleep(sleep_time)
            
            """# Only pause the CPU if the gap is meaningful
            if sleep_time > MIN_SLEEP_THRESHOLD:
                time.sleep(sleep_time)
            """
        if params is None:
            continue
        
        # Process the current tick
        price_change = df_full['price_change'].iloc[current_tick]
        if pd.isna(price_change):
            continue

            
        if current_tick > 1:
            p_change = df_full["price_change"].iloc[current_tick]

            if p_change > DELTA:
                ts1.append(df_full["sec_t"].iloc[current_tick])
                if len(ts1) > 50:
                    ts1.pop(0)
            if p_change < - DELTA:
                ts0.append(df_full["sec_t"].iloc[current_tick])
                if len(ts0) > 50:
                    ts0.pop(0)

        lam0, lam1 = calculate_intensities(params, ts0, ts1, current_time)

        if last_flag == 49:
            payload = {"time: ": current_time,
                       "intensities:": [float(lam0), float(lam1)]
                      }

            with open(int_file, "a") as f:
                f.write(json.dumps(payload) + "\n")
                print("Dumped intensities to .json file")
            
        
        # Calculate Intensity Imbalance
        """imbalance = lam0 - lam1
        CONFIDENCE_THRESHOLD = 0.2 # I HONESTLY DON'T KNOW!!!!!

        
        # 3-CLASS LOGIC (UP=0, DOWN=2, SAME=1) (due to indexing of confusion matrix)
        if imbalance > CONFIDENCE_THRESHOLD:
            predicted_event = 2 # DOWN
        elif imbalance < -CONFIDENCE_THRESHOLD:
            predicted_event = 0 # UP
        else:
            predicted_event = 1 # SAME"""

        int_ratio = lam0/lam1
        if int_ratio > 2:
            predicted_event = 2 # DOWN
        elif int_ratio < 0.5:
            predicted_event = 0 # UP
        else:
            predicted_event = 1 # SAME


        #TODO: Csv dosyasında değerlere bakarak (ve triallardan) adam akıllı theta belirle
        THETA = 0.002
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

    # Evaluation of model (TODO: Update these too, they can be a bit more useful tbh)
    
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
    #print("\n" + "="*50)

    #print("ECONOMIC METRIC: REALIZED P&L (1-Tick Hold)")
    #print("="*50)

    # Şu anlık kazanç bir şey ifade etmiyor, zaten borsa işlem ücreti platformdan platforma değişmiyor muydu ya?
    """
    cumulative_pnl = 0.0
    total_trades = 0
    winning_trades = 0
    
    # Extract raw bid/ask arrays to calculate the cost of crossing the spread
    scale = 1000.0 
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
"""

# main execution part

if __name__ == "__main__":
    DATA_FILE = Path("AKBNK_20240816.csv") 
    trial_name = input("Enter a name for the trial: ")

    PARAM_FILE = "params_" + trial_name + ".json"
    INT_FILE = "intensities_" + trial_name + ".json"

    print("=== Starting the Simulation ===")
    
    # Creating Shared Memory Objects in RAM to leave SSD in peace
    # 'i' = integer, 'd' = double precision float
    shared_tick = Value('i', 0)  #current processed tick in market
    shared_flag = Value('i', 0)  # Acts as a couter that is updated everytime there are new params available

    # Array to hold all parameters
    shared_params = Array('d', [0.0] * 10) 

    # Pass the memory addresses into the processes
    estimator_process = Process(target=run_estimator, args=(DATA_FILE, shared_tick, shared_params, shared_flag, PARAM_FILE))
    predictor_process = Process(target=run_predictor, args=(DATA_FILE, shared_tick, shared_params, shared_flag, INT_FILE))

    estimator_process.start()
    predictor_process.start()

    predictor_process.join() 
    estimator_process.terminate() 
    
    print("=== SIMULATION COMPLETE ===")