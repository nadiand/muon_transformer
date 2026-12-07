import argparse
import keras
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import roc_curve, auc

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
    nr_samples = 0
    all_X_test, all_y_test, all_raw_preds = [], [], []
    all_preds_hitlevel, all_labels_hitlevel = [], []
    for station in [0, 2, 4]:
        model = load_model(model_name+f"_{station}.keras")
        hits_station, labels_station = get_station_data_tube(hits, labels, station)

        preds, lbls, X_test, preds_raw, y_test = predict_station(hits_station, labels_station, model, station)

        all_X_test.append(X_test)
        all_y_test.append(y_test)
        all_raw_preds.append(preds_raw)
        nr_samples = hits_station.shape[0] # since get_station_data can remove a few events

        all_preds_hitlevel.append(preds)
        all_labels_hitlevel.append(lbls)

    return all_X_test, all_y_test, all_raw_preds, nr_samples, all_preds_hitlevel, all_labels_hitlevel

def calculate_BR_SE(all_X_test, all_y_test, all_raw_preds, nr_samples): # TODO replace with more concise code !!!! from one of the test files
    efficiency_scores, rejection_scores = [], []
    for thresh in np.arange(0.0, 1.0, 0.01):
        correct_hits_per_station = np.zeros((nr_samples, 3), dtype=int)
        fp_per_station = np.zeros((nr_samples, 3), dtype=int)
        false_positives, all_bckg, all_pos, true_neg = 0, 0, 0, 0
        event_size_after, event_size_before = 0, 0
        nr_signal_events = 0

        # Purity of selected hits in signal-containing events
        signal_hits_before     = np.zeros(3, dtype=int)
        background_hits_before = np.zeros(3, dtype=int)
        signal_hits_after      = np.zeros(3, dtype=int)
        background_hits_after  = np.zeros(3, dtype=int)

        for st_ind in [0, 1, 2]:
            station_x = all_X_test[st_ind]
            station_y = np.array(all_y_test[st_ind])
            station_pred = (all_raw_preds[st_ind] > thresh).astype(int)

            # calculating signal purity
            for event in range(len(station_x)):
                signal = all(np.any(all_y_test[st][event] == 1) for st in range(3))
                if signal:
                    valid = station_y[event] != PADDING_VALUE
                    # Initial composition of the event
                    signal_hits_before[st_ind] += np.sum(station_y[event][valid] == 1)
                    background_hits_before[st_ind] += np.sum(station_y[event][valid] == 0)
                    # Composition after transformer selection
                    signal_hits_after[st_ind] += np.sum((station_y[event] == 1) & (station_pred[event] == 1) & valid)
                    background_hits_after[st_ind] += np.sum((station_y[event] == 0) & (station_pred[event] == 1) & valid)
            # -------------------------

            for event in range(len(station_x)):
                signal = all(np.any(all_y_test[st][event] == 1) for st in range(3))
                if signal and st_ind == 0:
                    nr_signal_events += 1

                correct, fp = 0, 0
                for i in range(len(station_x[event])):
                    if station_y[event][i] == PADDING_VALUE:
                        continue
                    if station_y[event][i] == 1 and station_pred[event][i] == 1 and signal:
                        correct += 1
                    if station_y[event][i] == 0 and station_pred[event][i] == 1 and not signal:
                        false_positives += 1
                        fp += 1
                    elif (station_y[event][i] == 0 and station_pred[event][i] == 0):
                        true_neg += 1
                correct_hits_per_station[event, st_ind] = correct
                fp_per_station[event, st_ind] = fp

            mask = station_y != PADDING_VALUE
            all_bckg += np.sum((station_y[mask] == 0))
            all_pos += np.sum((station_pred[mask] == 1))

            event_size_before += np.sum((station_y[mask] < 3))
            event_size_after += np.sum((station_pred[mask] == 1))

        nr_correctly_reconstructed_muons = np.sum(
            (correct_hits_per_station[:, 0] >= 3) &
            (correct_hits_per_station[:, 1] >= 3) &
            (correct_hits_per_station[:, 2] >= 3)
        )
        nr_falsely_reconstructed_muons = np.sum(
            (fp_per_station[:, 0] >= 3) & (fp_per_station[:, 1] >= 3) & (fp_per_station[:, 2] >= 3)
        )

        nr_bckg = nr_samples-nr_signal_events
        print(nr_signal_events, nr_bckg, nr_samples)

        muon_efficiency = (nr_correctly_reconstructed_muons/nr_signal_events)*100
        bck_rejection = (1-(nr_falsely_reconstructed_muons/nr_bckg))*100
        efficiency_scores.append(muon_efficiency)
        rejection_scores.append(bck_rejection)

        print(f"RESULTS FOR THRESHOLD={thresh}")
        print(f"Muons with at least 3 correctly identified hits per station: {nr_correctly_reconstructed_muons}")
        print(f"So muon efficiency is {(nr_correctly_reconstructed_muons/nr_signal_events)*100:.2f}%")
        print(f"Empty events identified as signal: {nr_falsely_reconstructed_muons}")
        print(f"So background reduction rate: {(1-(nr_falsely_reconstructed_muons/(nr_samples-nr_signal_events)))*100:.2f}%")
        print(f"Background reduction rate within event: {(true_neg/all_bckg)*100:.2f}% background hits removed")
        print(f"Around {(false_positives/all_pos)*100:.2f}% of the predicted signal hits are background hits")
        print(f"Event size reduction: {np.mean((event_size_before-event_size_after)/event_size_before)*100:.2f}% fewer hits")

        def purity(sig, bkg):
            tot = sig + bkg
            return np.where(tot > 0, sig / np.maximum(tot, 1) * 100, np.nan)

        initial_purity = purity(signal_hits_before, background_hits_before)   # shape (3,)
        final_purity   = purity(signal_hits_after,  background_hits_after)    # shape (3,)

        for st_ind, station in enumerate([0, 2, 4]):
            print(f"Station {station}: initial purity {initial_purity[st_ind]:.2f}%, "
                f"final purity {final_purity[st_ind]:.2f}%")

        # combined value
        comb_initial = signal_hits_before.sum() / (signal_hits_before.sum() + background_hits_before.sum()) * 100
        comb_final   = signal_hits_after.sum()  / max(signal_hits_after.sum() + background_hits_after.sum(), 1) * 100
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

    # Load testing data
    data = np.load(args.data_path, allow_pickle=True)
    labels = data['labels']
    hits = data['layer_tube']
    hits = hits[:,:,:3]

    all_X_test, all_y_test, all_raw_preds, nr_samples, all_preds_hitlevel, all_labels_hitlevel = predict_sector(hits, labels, args.model_name)
    efficiency_scores, rejection_scores = calculate_BR_SE(all_X_test, all_y_test, all_raw_preds, nr_samples)
    plot_BR_SE(efficiency_scores, rejection_scores)
    hitlevel_evaluation(all_preds_hitlevel, all_labels_hitlevel)
