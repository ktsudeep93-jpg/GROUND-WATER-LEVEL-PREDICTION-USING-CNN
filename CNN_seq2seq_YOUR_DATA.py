# -*- coding: utf-8 -*-
"""
CNN seq2seq - Adapted for YOUR monthly train_data.xlsx
======================================================
Original author : Andreas Wunsch (2020)
Adapted for     : monthly multi-village data
                  columns: time, village, gwl, rainfall,
                           temp(max), temp(min), temp(avg)

Changes made:
  1. Loads train_data.xlsx instead of GWData/ + MeteoData/
  2. Monthly settings (seq_length, output_seq_length, test dates)
  3. Uses Rainfall + Temp(avg)  [rH and Tsin disabled by default]
  4. Loops over your villages
  5. Bayesian Optimization ranges reduced for short monthly series
"""

# reproducibility
from numpy.random import seed
seed(1)
import tensorflow as tf
tf.random.set_seed(1)

import numpy as np
from bayes_opt import BayesianOptimization
from bayes_opt.logger import JSONLogger
from bayes_opt.event import Events
from bayes_opt.util import load_logs
import os
import pandas as pd
import keras as ks
import datetime
from scipy import stats
from matplotlib import pyplot
from sklearn.preprocessing import MinMaxScaler

# ============================================================
# PATH TO YOUR DATA  ← change if needed
# ============================================================
DATA_FILE = "train_data.xlsx"
# Possible locations (first existing file is used)
POSSIBLE_PATHS = [
    DATA_FILE,
    "/home/workdir/attachments/train_data.xlsx",
    "/content/train_data.xlsx",
]

# ============================================================
# LOAD YOUR EXCEL ONCE AND PREPARE PER-VILLAGE TABLES
# ============================================================
def load_all_data():
    path = None
    for p in POSSIBLE_PATHS:
        if os.path.exists(p):
            path = p
            break
    if path is None:
        raise FileNotFoundError(
            "train_data.xlsx not found. Put it in the same folder or set DATA_FILE."
        )

    df = pd.read_excel(path)
    df.columns = [c.strip().lower() for c in df.columns]

    # Standardise column names
    rename = {
        "temp(avg)": "T",
        "temp(max)": "Tmax",
        "temp(min)": "Tmin",
        "gwl": "GWL",
        "rainfall": "P",
        "village": "village",
        "time": "Date",
    }
    df = df.rename(columns=rename)

    if not pd.api.types.is_datetime64_any_dtype(df["Date"]):
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    df["village"] = df["village"].astype(str).str.strip()
    df = df.sort_values(["village", "Date"]).reset_index(drop=True)

    # Keep only needed columns + add dummy rH / Tsin (so original logic still works)
    for col in ["GWL", "P", "T"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["rH"] = 0.0      # humidity not available → always 0
    df["Tsin"] = 0.0    # optional sine feature → always 0

    print(f"Loaded {path}")
    print(f"  Rows     : {len(df)}")
    print(f"  Villages : {df['village'].nunique()}")
    print(f"  Period   : {df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


# Global table (loaded once)
ALL_DATA = None
VILLAGE_LIST = None


def load_RM_GW_and_HYRAS_Data(i):
    """
    Compatible with original function signature.
    Returns (data, Well_ID) for village index i.
    data has DatetimeIndex and columns: GWL, P, rH, T, Tsin
    """
    global ALL_DATA, VILLAGE_LIST
    if ALL_DATA is None:
        ALL_DATA = load_all_data()
        VILLAGE_LIST = sorted(ALL_DATA["village"].unique().tolist())

    Well_ID = VILLAGE_LIST[i]
    grp = ALL_DATA[ALL_DATA["village"] == Well_ID].copy()
    grp = grp.set_index("Date")
    grp = grp[["GWL", "P", "rH", "T", "Tsin"]].sort_index()

    # Drop rows where GWL is missing (required target)
    grp = grp.dropna(subset=["GWL"])

    return grp, Well_ID


def split_data(data, GLOBAL_SETTINGS):
    dataset = data[(data.index < GLOBAL_SETTINGS["test_start"])]

    TrainingData = dataset[0:round(0.8 * len(dataset))]
    StopData = dataset[round(0.8 * len(dataset)) + 1:round(0.9 * len(dataset))]
    StopData_ext = dataset[
        round(0.8 * len(dataset)) + 1 - GLOBAL_SETTINGS["seq_length"]:
        round(0.9 * len(dataset))
    ]
    OptData = dataset[round(0.9 * len(dataset)) + 1:]
    OptData_ext = dataset[
        round(0.9 * len(dataset)) + 1 - GLOBAL_SETTINGS["seq_length"]:
    ]

    TestData = data[
        (data.index >= GLOBAL_SETTINGS["test_start"]) &
        (data.index <= GLOBAL_SETTINGS["test_end"])
    ]
    TestData_ext = pd.concat(
        [dataset.iloc[-GLOBAL_SETTINGS["seq_length"]:], TestData], axis=0
    )

    return (TrainingData, StopData, StopData_ext,
            OptData, OptData_ext, TestData, TestData_ext)


def extract_PI1_testdata(data, GLOBAL_SETTINGS):
    dataset = data[(data.index < GLOBAL_SETTINGS["test_start"])]
    start = dataset.shape[0] - 1
    Testdata_PI1 = data["GWL"][start:-1]
    return Testdata_PI1


def split_sequences(data, GLOBAL_SETTINGS):
    X, y = list(), list()
    for i in range(len(data)):
        end_ix = i + GLOBAL_SETTINGS["seq_length"]
        out_end_ix = end_ix + GLOBAL_SETTINGS["output_seq_length"]
        if out_end_ix > len(data):
            break
        # columns: 0=GWL, 1:=features → use features as X, GWL as y
        seq_x = data[i:end_ix, 1:]
        seq_y = data[end_ix:out_end_ix, 0]
        X.append(seq_x)
        y.append(seq_y)
    return np.array(X), np.array(y)


def gwmodel(ini, GLOBAL_SETTINGS, X_train, Y_train, X_stop, Y_stop):
    seed(ini)
    tf.random.set_seed(ini)

    model = ks.models.Sequential()
    model.add(ks.layers.convolutional.Conv1D(
        filters=GLOBAL_SETTINGS["filters"],
        kernel_size=GLOBAL_SETTINGS["kernel_size"],
        padding="same",
        activation="relu",
        input_shape=(GLOBAL_SETTINGS["seq_length"], X_train.shape[2])
    ))
    model.add(ks.layers.convolutional.MaxPooling1D(padding="same"))
    model.add(ks.layers.Flatten())
    model.add(ks.layers.Dense(GLOBAL_SETTINGS["dense_size"], activation="relu"))
    model.add(ks.layers.Dense(GLOBAL_SETTINGS["output_seq_length"], activation="linear"))

    # Adam – compatible with newer Keras (learning_rate instead of lr)
    try:
        optimizer = ks.optimizers.Adam(
            learning_rate=GLOBAL_SETTINGS["learning_rate"],
            epsilon=1e-3,
            clipnorm=1.0 if GLOBAL_SETTINGS["clip_norm"] else None
        )
    except TypeError:
        optimizer = ks.optimizers.Adam(
            lr=GLOBAL_SETTINGS["learning_rate"],
            epsilon=1e-3,
            clipnorm=GLOBAL_SETTINGS["clip_norm"],
            clipvalue=GLOBAL_SETTINGS["clip_value"]
        )

    model.compile(loss="mse", optimizer=optimizer, metrics=["mse"])

    es = ks.callbacks.EarlyStopping(
        monitor="val_loss", mode="min", verbose=0, patience=5
    )

    model.fit(
        X_train, Y_train,
        validation_data=(X_stop, Y_stop),
        epochs=GLOBAL_SETTINGS["epochs"],
        verbose=0,
        batch_size=GLOBAL_SETTINGS["batch_size"],
        callbacks=[es]
    )
    return model


def bayesOpt_function(pp, densesize, seqlength, batchsize, filters, rH, T, Tsin):
    densesize_int = int(densesize)
    seqlength_int = int(seqlength)
    batchsize_int = int(batchsize)
    filters_int = int(filters)
    pp = int(pp)
    rH = int(round(rH))
    T = int(round(T))
    Tsin = int(round(Tsin))
    return bayesOpt_function_with_discrete_params(
        pp, densesize_int, seqlength_int, batchsize_int, filters_int, rH, T, Tsin
    )


def bayesOpt_function_with_discrete_params(
    pp, densesize_int, seqlength_int, batchsize_int, filters_int, rH, T, Tsin
):
    assert type(densesize_int) == int
    assert type(seqlength_int) == int
    assert type(batchsize_int) == int
    assert type(filters_int) == int

    # ---------- MONTHLY SETTINGS ----------
    GLOBAL_SETTINGS = {
        "pp": pp,
        "batch_size": batchsize_int,
        "kernel_size": 3,
        "dense_size": densesize_int,
        "filters": filters_int,
        "seq_length": seqlength_int,
        "output_seq_length": 3,          # forecast 3 months
        "clip_norm": True,
        "clip_value": 1,
        "epochs": 30,
        "learning_rate": 1e-3,
        # Adjust test period to YOUR data (2022-2025)
        "test_start": pd.to_datetime("2024-07-01"),
        "test_end":   pd.to_datetime("2025-12-31"),
    }

    data, Well_ID = load_RM_GW_and_HYRAS_Data(GLOBAL_SETTINGS["pp"])

    # Drop unused meteo columns
    if rH == 0 and "rH" in data.columns:
        data = data.drop(columns="rH")
    if T == 0 and "T" in data.columns:
        data = data.drop(columns="T")
    if Tsin == 0 and "Tsin" in data.columns:
        data = data.drop(columns="Tsin")

    # Need enough data
    if len(data) < GLOBAL_SETTINGS["seq_length"] + GLOBAL_SETTINGS["output_seq_length"] + 10:
        return -10.0   # very bad score → skip this village / setting

    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler_gwl = MinMaxScaler(feature_range=(-1, 1))
    scaler_gwl.fit(pd.DataFrame(data["GWL"]))
    data_n = pd.DataFrame(
        scaler.fit_transform(data), index=data.index, columns=data.columns
    )

    (TrainingData, StopData, StopData_ext,
     OptData, OptData_ext, TestData, TestData_ext) = split_data(data, GLOBAL_SETTINGS)
    (TrainingData_n, StopData_n, StopData_ext_n,
     OptData_n, OptData_ext_n, TestData_n, TestData_ext_n) = split_data(data_n, GLOBAL_SETTINGS)

    X_train, Y_train = split_sequences(TrainingData_n.values, GLOBAL_SETTINGS)
    X_stop, Y_stop   = split_sequences(StopData_ext_n.values, GLOBAL_SETTINGS)
    X_opt, Y_opt     = split_sequences(OptData_ext_n.values, GLOBAL_SETTINGS)

    if len(X_train) < 5 or len(X_opt) < 2:
        return -10.0

    inimax = 3   # fewer initialisations because data is short
    # For monthly data we take every sample (no day-of-month filter)
    X_opt_reduced = X_opt
    Y_opt_reduced = Y_opt

    optresults_members = np.full(
        (len(OptData_n), len(X_opt_reduced), inimax), np.nan
    )

    for ini in range(inimax):
        model = gwmodel(ini, GLOBAL_SETTINGS, X_train, Y_train, X_stop, Y_stop)
        for i in range(len(X_opt_reduced)):
            opt_sim_n = model.predict(
                X_opt_reduced[i].reshape(1, X_opt_reduced.shape[1], X_opt_reduced.shape[2]),
                verbose=0
            )
            opt_sim = scaler_gwl.inverse_transform(opt_sim_n)
            # place the forecast starting at the correct index
            start_idx = i  # simplified placement for monthly
            end_idx = start_idx + GLOBAL_SETTINGS["output_seq_length"]
            if end_idx <= optresults_members.shape[0]:
                optresults_members[start_idx:end_idx, i, ini] = opt_sim.reshape(-1)

    opt_sim_median = np.nanmedian(optresults_members, axis=2)

    errors = np.full((opt_sim_median.shape[1], 6), np.nan)
    for i in range(opt_sim_median.shape[1]):
        sim = opt_sim_median[:, i].reshape(-1, 1)
        sim = sim[~np.isnan(sim)].reshape(-1, 1)
        if len(sim) == 0:
            continue
        obs = scaler_gwl.inverse_transform(Y_opt_reduced[i].reshape(-1, 1))
        if len(obs) != len(sim):
            m = min(len(obs), len(sim))
            obs, sim = obs[:m], sim[:m]

        err = sim - obs
        rng = np.max(data["GWL"]) - np.min(data["GWL"])
        if rng == 0:
            rng = 1.0
        err_rel = err / rng
        err_nash = obs - np.mean(data["GWL"][data.index < GLOBAL_SETTINGS["test_start"]])

        errors[i, 0] = 1 - (np.sum(err ** 2) / (np.sum(err_nash ** 2) + 1e-8))
        r = stats.linregress(sim[:, 0], obs[:, 0])
        errors[i, 1] = r.rvalue ** 2
        errors[i, 2] = np.sqrt(np.mean(err ** 2))
        errors[i, 3] = np.sqrt(np.mean(err_rel ** 2)) * 100
        errors[i, 4] = np.mean(err)
        errors[i, 5] = np.mean(err_rel) * 100

    m_error = np.nanmedian(errors, axis=0)
    return float(m_error[0] + m_error[1])   # NSE + R²


def simulate_testset(pp, densesize_int, seqlength_int, batchsize_int,
                     filters_int, rH, T, Tsin):
    GLOBAL_SETTINGS = {
        "pp": pp,
        "batch_size": batchsize_int,
        "kernel_size": 3,
        "dense_size": densesize_int,
        "filters": filters_int,
        "seq_length": seqlength_int,
        "output_seq_length": 3,
        "clip_norm": True,
        "clip_value": 1,
        "epochs": 30,
        "learning_rate": 1e-3,
        "test_start": pd.to_datetime("2024-07-01"),
        "test_end":   pd.to_datetime("2025-12-31"),
    }

    data, Well_ID = load_RM_GW_and_HYRAS_Data(GLOBAL_SETTINGS["pp"])

    if rH == 0 and "rH" in data.columns:
        data = data.drop(columns="rH")
    if T == 0 and "T" in data.columns:
        data = data.drop(columns="T")
    if Tsin == 0 and "Tsin" in data.columns:
        data = data.drop(columns="Tsin")

    scaler = MinMaxScaler(feature_range=(-1, 1))
    scaler_gwl = MinMaxScaler(feature_range=(-1, 1))
    scaler_gwl.fit(pd.DataFrame(data["GWL"]))
    data_n = pd.DataFrame(
        scaler.fit_transform(data), index=data.index, columns=data.columns
    )

    (TrainingData, StopData, StopData_ext,
     OptData, OptData_ext, TestData, TestData_ext) = split_data(data, GLOBAL_SETTINGS)
    (TrainingData_n, StopData_n, StopData_ext_n,
     OptData_n, OptData_ext_n, TestData_n, TestData_ext_n) = split_data(data_n, GLOBAL_SETTINGS)

    X_train, Y_train = split_sequences(TrainingData_n.values, GLOBAL_SETTINGS)
    X_stop, Y_stop   = split_sequences(StopData_ext_n.values, GLOBAL_SETTINGS)
    X_test, Y_test   = split_sequences(TestData_ext_n.values, GLOBAL_SETTINGS)

    if len(X_train) < 5 or len(X_test) < 1:
        print(f"[{Well_ID}] Not enough data for test – skipped")
        return None, None, None, None, None, Well_ID

    inimax = 5
    X_test_reduced = X_test
    Y_test_reduced = Y_test

    testresults_members = np.full(
        (len(TestData_n), len(X_test_reduced), inimax), np.nan
    )

    for ini in range(inimax):
        model = gwmodel(ini, GLOBAL_SETTINGS, X_train, Y_train, X_stop, Y_stop)
        for i in range(len(X_test_reduced)):
            test_sim_n = model.predict(
                X_test_reduced[i].reshape(1, X_test_reduced.shape[1], X_test_reduced.shape[2]),
                verbose=0
            )
            test_sim = scaler_gwl.inverse_transform(test_sim_n)
            start_idx = i
            end_idx = start_idx + GLOBAL_SETTINGS["output_seq_length"]
            if end_idx <= testresults_members.shape[0]:
                testresults_members[start_idx:end_idx, i, ini] = test_sim.reshape(-1)

    test_sim_median = np.nanmedian(testresults_members, axis=2)

    # scores
    errors = np.full((test_sim_median.shape[1], 7), np.nan)
    for i in range(test_sim_median.shape[1]):
        sim = test_sim_median[:, i].reshape(-1, 1)
        sim = sim[~np.isnan(sim)].reshape(-1, 1)
        if len(sim) == 0:
            continue
        obs = scaler_gwl.inverse_transform(Y_test_reduced[i].reshape(-1, 1))
        m = min(len(obs), len(sim))
        obs, sim = obs[:m], sim[:m]

        err = sim - obs
        rng = np.max(data["GWL"]) - np.min(data["GWL"])
        if rng == 0:
            rng = 1.0
        err_rel = err / rng
        err_nash = obs - np.mean(data["GWL"][data.index < GLOBAL_SETTINGS["test_start"]])

        errors[i, 0] = 1 - (np.sum(err ** 2) / (np.sum(err_nash ** 2) + 1e-8))
        r = stats.linregress(sim[:, 0], obs[:, 0])
        errors[i, 1] = r.rvalue ** 2
        errors[i, 2] = np.sqrt(np.mean(err ** 2))
        errors[i, 3] = np.sqrt(np.mean(err_rel ** 2)) * 100
        errors[i, 4] = np.mean(err)
        errors[i, 5] = np.mean(err_rel) * 100
        errors[i, 6] = np.nan   # PI not calculated in this simplified version

    m_error = np.nanmedian(errors, axis=0)
    scores = pd.DataFrame(
        [m_error[:7]],
        columns=["NSE", "R2", "RMSE", "rRMSE", "Bias", "rBias", "PI"]
    )
    print(scores)

    return scores, TestData, inimax, testresults_members, test_sim_median, Well_ID


class newJSONLogger(JSONLogger):
    def __init__(self, path):
        self._path = None
        super(JSONLogger, self).__init__()
        self._path = path if path.endswith(".json") else path + ".json"


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":

    # Force CPU (remove if you have a working GPU setup)
    with tf.device("/cpu:0"):

        time1 = datetime.datetime.now()
        os.makedirs("./results", exist_ok=True)
        os.chdir("./results")

        # Load once to know how many villages
        _ = load_RM_GW_and_HYRAS_Data(0)
        n_villages = len(VILLAGE_LIST)
        print(f"\nTotal villages to process: {n_villages}")
        print("Villages:", VILLAGE_LIST)

        # You can limit the number of villages for a quick test:
        # n_villages = min(3, n_villages)   # ← uncomment to test only first 3

        for pp in range(n_villages):
            time_single = datetime.datetime.now()
            seed(1)
            tf.random.set_seed(1)

            _, Well_ID = load_RM_GW_and_HYRAS_Data(pp)
            print(f"\n{'='*60}")
            print(f"Village {pp+1}/{n_villages}: {Well_ID}")
            print(f"{'='*60}")

            # ---- Bayesian Optimization ranges (monthly-friendly) ----
            pbounds = {
                "pp": (pp, pp),
                "seqlength": (6, 18),      # 6–18 months history
                "densesize": (16, 128),
                "batchsize": (4, 32),
                "filters": (8, 64),
                "rH": (0, 0),              # force OFF (no humidity)
                "T": (0, 1),               # allow temperature on/off
                "Tsin": (0, 0),            # force OFF
            }

            optimizer = BayesianOptimization(
                f=bayesOpt_function,
                pbounds=pbounds,
                random_state=1,
                verbose=0,
            )

            log_file = f"./logs_CNN_seq2seq_{Well_ID}.json"
            log_already_available = 0
            if os.path.isfile(log_file):
                load_logs(optimizer, logs=[log_file])
                print(f"Loaded existing optimizer ({len(optimizer.space)} points)")
                log_already_available = 1

            logger = newJSONLogger(path=log_file)
            optimizer.subscribe(Events.OPTIMIZATION_STEP, logger)

            # Initial random exploration
            if log_already_available == 0:
                optimizer.maximize(init_points=10, n_iter=0, acq="ei", xi=0.05)

            # Bayesian steps (keep short because data is limited)
            for _ in range(15):
                optimizer.maximize(init_points=0, n_iter=1, acq="ei", xi=0.05)

            print(f"\nBEST for {Well_ID}:\t{optimizer.max}")

            # Best hyper-parameters
            params = optimizer.max["params"]
            densesize_int = int(params["densesize"])
            seqlength_int = int(params["seqlength"])
            batchsize_int = int(params["batchsize"])
            filters_int   = int(params["filters"])
            rH   = int(round(params["rH"]))
            T    = int(round(params["T"]))
            Tsin = int(round(params["Tsin"]))

            # Final test evaluation
            result = simulate_testset(
                pp, densesize_int, seqlength_int, batchsize_int,
                filters_int, rH, T, Tsin
            )
            if result[0] is None:
                continue

            scores, TestData, inimax, testresults_members, test_sim_median, Well_ID = result

            # ---- Plot ----
            pyplot.figure(figsize=(12, 5))
            for i in range(testresults_members.shape[1]):
                for ii in range(testresults_members.shape[2]):
                    pyplot.plot(
                        TestData.index, testresults_members[:, i, ii],
                        "r", alpha=0.08, label="_nolegend_"
                    )
            if test_sim_median is not None and test_sim_median.shape[1] > 0:
                pyplot.plot(
                    TestData.index, test_sim_median[:, 0],
                    "r", label="simulated median", linewidth=1.5
                )
                for i in range(1, test_sim_median.shape[1]):
                    pyplot.plot(TestData.index, test_sim_median[:, i], "r", label="_nolegend_")

            pyplot.plot(TestData.index, TestData["GWL"], "b", label="observed", linewidth=1.5)
            pyplot.title(f"CNN seq2seq (3-month forecast): {Well_ID}", size=14)
            pyplot.ylabel("GWL", size=12)
            pyplot.xlabel("Date", size=12)
            pyplot.legend(fontsize=10)
            pyplot.tight_layout()

            s = (
                f"NSE = {scores.NSE[0]:.2f}\n"
                f"R²  = {scores.R2[0]:.2f}\n"
                f"RMSE = {scores.RMSE[0]:.2f}\n"
                f"filters = {filters_int}\n"
                f"dense = {densesize_int}\n"
                f"seq_len = {seqlength_int}\n"
                f"batch = {batchsize_int}\n"
                f"T = {T}"
            )
            pyplot.figtext(0.87, 0.45, s, bbox=dict(facecolor="white", alpha=0.8), fontsize=9)
            pyplot.savefig(f"{Well_ID}_testset_CNN_seq2seq.png", dpi=200)
            pyplot.close()

            # Log summary
            with open(f"log_summary_CNN_seq2seq_{Well_ID}.txt", "w") as f:
                f.write(f"BEST for {Well_ID}\n\n{s}\n\n")
                f.write(f"max iteration = {len(optimizer.res)}\n")
                for i, res in enumerate(optimizer.res):
                    f.write(f"Iteration {i+1}: {res}\n")

            print(f"Finished {Well_ID} in {datetime.datetime.now() - time_single}")

        print(f"\nTotal time: {datetime.datetime.now() - time1}")
        print("All done. Results are in the ./results folder.")
