import argparse
import keras
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import train_test_split

from train import normalize_data, PADDING_VALUE
from custom_masked_metrics import masked_accuracy, masked_hybrid_loss
from split_station import get_station_data_tube
from distance_mask import DistanceAttnMask


def load_model(model_name):
    model = keras.models.load_model(model_name, custom_objects={
        'DistanceAttnMask': DistanceAttnMask,
        'masked_hybrid_loss': masked_hybrid_loss,
        'masked_accuracy': masked_accuracy,
    }, compile=False)
    model.summary()

    return model


def predict_station(hits, labels, model, idx):
    # Normalize using train statistics
    data = data = np.load(f"norm_data_station{idx}.npz", allow_pickle=True)
    means, stds = data['means'], data['stds']
    data_norm_test, _, _ = normalize_data(hits, means, stds)
    X_norm_test = np.array(data_norm_test)
    layer_ids_test, tube_ids_test = hits[:,:,0], hits[:,:,1]

    padding_mask_test = (labels != PADDING_VALUE)

    # Make sure layer id is in (0, NR_LAYERS)
    if idx == 2:
        layer_ids_test[padding_mask_test] -= 8
    elif idx == 4:
        layer_ids_test[padding_mask_test] -= 14

    if not USE_DIST_MASK:
        padding_mask_test = tf.expand_dims(padding_mask_test, axis=1)

    if not USE_DIST_MASK and not USE_LOC_ENC:
        inputs = [X_norm_test, padding_mask_test]
    else:
        inputs = [X_norm_test, layer_ids_test, tube_ids_test, padding_mask_test]

    # Predict
    test_output = model.predict(inputs, batch_size=1)
    print("test_output shape = ", test_output.shape)

    # Unpadding for evaluation
    preds = test_output.squeeze(-1)
    flat_preds = preds.flatten()
    flat_labels = labels.flatten()
    if not USE_DIST_MASK:
        padding_mask_test = padding_mask_test.numpy()
    flat_mask = padding_mask_test.flatten()

    pred_masked = flat_preds[flat_mask]
    labels_masked = flat_labels[flat_mask]

    return pred_masked, labels_masked, hits, preds, labels


def predict_sector(hits, labels, model_name):
    all_X_test, all_y_test, all_raw_preds = [], [], []
    all_preds_hitlevel, all_labels_hitlevel = [], []
    for station in [0, 2, 4]:
        model = load_model(model_name+f"_station{station}.keras")
        hits_station, labels_station = get_station_data_tube(hits, labels, station)

        preds, lbls, X_test, preds_raw, y_test = predict_station(hits_station, labels_station, model, station)

        all_X_test.append(X_test)
        all_y_test.append(y_test)
        all_raw_preds.append(preds_raw)

        all_preds_hitlevel.append(preds)
        all_labels_hitlevel.append(lbls)

    return all_X_test, all_y_test, all_raw_preds, all_preds_hitlevel, all_labels_hitlevel


def _stack_stations(arrays, pad_value):
    """Stack 3 per-station arrays (N, L_station) into (3, N, L_max).
    The stations are padded to different lengths by get_station_data_tube,
    so they have to be re-padded to a common length before np.stack works."""
    max_len = max(a.shape[1] for a in arrays)
    out = np.full((len(arrays), arrays[0].shape[0], max_len), pad_value, dtype=float)
    for i, a in enumerate(arrays):
        out[i, :, :a.shape[1]] = a
    return out


def purity(sig, bkg):
    tot = sig + bkg
    return np.where(tot > 0, sig / np.maximum(tot, 1) * 100, np.nan)


def calculate_BR_SE(all_y_test, all_raw_preds, min_hits=3):
    Y = _stack_stations([np.asarray(y) for y in all_y_test], PADDING_VALUE)   # (3, N, L)
    P = _stack_stations([np.asarray(p) for p in all_raw_preds], 0.0)          # (3, N, L)
    n_events = Y.shape[1]

    # ---- quantities that don't depend on the threshold ----
    is_sig = (Y == 1)
    is_bkg = (Y == 0)
    valid = (Y != PADDING_VALUE)

    # Signal event = signal hits present in all 3 stations
    signal = is_sig.any(axis=2).all(axis=0)                  # (N,)
    nr_signal_events = int(signal.sum())
    nr_bckg = n_events - nr_signal_events
    print(nr_signal_events, nr_bckg, n_events)

    sig_ev = signal[None, :, None]                           # broadcast over (3, N, L)

    # Purity "before": hits inside signal-containing events, per station
    signal_hits_before = (is_sig & sig_ev).sum(axis=(1, 2))      # (3,)
    background_hits_before = (is_bkg & sig_ev).sum(axis=(1, 2))  # (3,)

    efficiency_scores, rejection_scores = [], []

    for thresh in np.arange(0.0, 1.0, 0.01):
        pred = P > thresh

        tp = is_sig & pred
        fp_hits = is_bkg & pred

        # Event-level SE / BR
        correct = tp.sum(axis=2)                              # (3, N)
        fp = fp_hits.sum(axis=2)                              # (3, N)

        st_ok = (correct >= min_hits) & signal[None, :]       # station reconstructed in a signal event
        st_fake = (fp >= min_hits) & ~signal[None, :]         # station fake in a background event

        n_correct_muons = st_ok.all(axis=0).sum()
        n_fake_muons = st_fake.all(axis=0).sum()

        muon_efficiency = 100 * n_correct_muons / max(nr_signal_events, 1)
        bck_rejection = 100 * (1 - n_fake_muons / max(nr_bckg, 1))
        efficiency_scores.append(muon_efficiency)
        rejection_scores.append(bck_rejection)

        # Purity (signal-containing events only)
        signal_hits_after = (tp & sig_ev).sum(axis=(1, 2))        # (3,)
        background_hits_after = (fp_hits & sig_ev).sum(axis=(1, 2))

        initial_purity = purity(signal_hits_before, background_hits_before)
        final_purity = purity(signal_hits_after, background_hits_after)

        comb_initial = signal_hits_before.sum() / max(signal_hits_before.sum() + background_hits_before.sum(), 1) * 100
        comb_final = signal_hits_after.sum() / max(signal_hits_after.sum() + background_hits_after.sum(), 1) * 100

        # Bookkeeping
        print(f"RESULTS FOR THRESHOLD={thresh:.2f}")
        print(f"Muons with at least {min_hits} correctly identified hits per station: {n_correct_muons}")
        print(f"So muon efficiency is {muon_efficiency:.2f}%")
        print(f"Empty events identified as signal: {n_fake_muons}")
        print(f"So background rejection is {bck_rejection:.2f}%")
        for st_ind, station in enumerate([0, 2, 4]):
            print(f"Station {station}: initial purity {initial_purity[st_ind]:.2f}%, "
                  f"final purity {final_purity[st_ind]:.2f}%")
        print(f"Initial sector signal purity: {comb_initial:.2f}%")
        print(f"Final sector signal purity:   {comb_final:.2f}%")
        print()

    return efficiency_scores, rejection_scores


def style_axis(ax):
    # Ticks on all four sides, pointing inward
    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
        length=5,
        width=1.0,
    )

    # Minor ticks as well
    ax.minorticks_on()
    ax.tick_params(
        axis="both",
        which="minor",
        direction="in",
        top=True,
        right=True,
        length=3,
        width=0.8,
    )

    # Make the frame slightly stronger
    for spine in ax.spines.values():
        spine.set_linewidth(1.0)

    # Subtle grid
    ax.grid(
        True,
        which="major",
        alpha=0.2,
        linewidth=0.7,
    )


plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,

    # Save figures cleanly
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,

    # Better line rendering
    "lines.linewidth": 1.8,
    "lines.markersize": 6,
})


def get_model_type():
    if USE_DIST_MASK:
        if USE_LOC_ENC:
            model_type = "DistMask+LocEnc"
        else:
            model_type = "DistMask"
    else:
        if USE_LOC_ENC:
            model_type = "LocEnc"
        else:
            model_type = "Baseline"
    return model_type


def plot_BR_SE(efficiency_scores, rejection_scores):
    model_type = get_model_type()

    fig, ax = plt.subplots(figsize=(7, 5))
    thresholds = np.linspace(0, 1, len(efficiency_scores))
    ax.plot(thresholds, efficiency_scores, c='#3F90DA', label='Signal Efficiency')
    ax.plot(thresholds, rejection_scores, c='#BD1F01', label='Background Rejection')
    ax.axhline(95, linestyle='--', c='black', label='95% Threshold')
    ax.set_xlabel("Model Output Threshold")
    ax.set_ylabel("Percent %")
    ax.set_xlim(0,1)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_title(f"Event-level performance of {model_type} model")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(f'performance_merged_{model_type}.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(efficiency_scores, rejection_scores)
    ax.set_xlabel("Signal efficiency [%]")
    ax.set_ylabel("Background rejection [%]")
    ax.set_title("Event-level performance for the whole sector")
    ax.grid(alpha=0.3)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(f"event_level_roc_{model_type}.png")
    plt.close(fig)


def hitlevel_evaluation(all_preds_hitlevel, all_labels_hitlevel):
    model_type = get_model_type()

    hit_preds_prob = np.concatenate(all_preds_hitlevel)   # continuous scores, 0-1
    hit_labels = np.concatenate(all_labels_hitlevel).astype(int)  # true 0/1 hit labels

    # Hit-level ROC + AUC
    fpr, tpr, _ = roc_curve(hit_labels, hit_preds_prob)
    hit_auc = auc(fpr, tpr)
    print(f"Hit-level AUC: {hit_auc:.4f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"ROC curve (AUC = {hit_auc:.3f})")
    ax.plot([0, 1], [0, 1], '--', c='gray', label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(alpha=0.3)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(f"hitlevel_roc_{model_type}.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(hit_preds_prob[hit_labels==1], label='Signal', color='dodgerblue', histtype='step', linewidth=1.5)
    ax.hist(hit_preds_prob[hit_labels==0], label='Background', color='red', histtype='step', linewidth=1.5)
    ax.legend(frameon=False)
    ax.set_yscale('log')
    ax.set_ylabel("Counts")
    ax.set_xlabel("Model output")
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(f"model_preds_{model_type}.png")
    plt.close(fig)


def parse_arguments():
    ap = argparse.ArgumentParser(description="Training of a Transformer model for muon hit identification")
    ap.add_argument("--data-path", required=True, help="Path to dataset npz")
    ap.add_argument("--model-name", default="transformer_muon_filter", help="Name of trained model to test")
    ap.add_argument("--use-dist-mask", action="store_true", help="Enable distance masking")
    ap.add_argument("--use-loc-enc", action="store_true", help="Enable location encoding")
    args = ap.parse_args()
    return args

if __name__ == "__main__":
    args = parse_arguments()
    global USE_DIST_MASK, USE_LOC_ENC
    USE_DIST_MASK = args.use_dist_mask
    USE_LOC_ENC = args.use_loc_enc

    # Load data and take testing set only
    data = np.load(args.data_path, allow_pickle=True)
    labels = data['labels']
    hits = data['layer_tube']
    hits = hits[:,:,:3]

    X_train_full, X_test, y_train_full, y_test = train_test_split(hits, labels, test_size=0.15, random_state=42)
    
    all_X_test, all_y_test, all_raw_preds, all_preds_hitlevel, all_labels_hitlevel = predict_sector(X_test, y_test, args.model_name)
    efficiency_scores, rejection_scores = calculate_BR_SE(all_y_test, all_raw_preds)
    plot_BR_SE(efficiency_scores, rejection_scores)
    hitlevel_evaluation(all_preds_hitlevel, all_labels_hitlevel)
