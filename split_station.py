import numpy as np


def get_station_data_tube(hits, labels, station_id):

    assert station_id in [0,2,4]

    filtered_hits, filtered_labels = [], []
    for i in range(len(hits)):
        sample = hits[i]
        lbls = labels[i]

        # Remove padding
        valid = lbls != -2
        sample = sample[valid]
        lbls = lbls[valid]

        # Take only hits from corresponding station
        if station_id == 0:
            mask = (sample[:,0] < 8) & (sample[:,0] >= 0)
        elif station_id == 2:
            mask = (sample[:,0] < 14) & (sample[:,0] >= 8)
        else:
            mask = (sample[:,0] >= 14)

        filtered_sample = sample[mask]
        filtered_lbl = lbls[mask]

        filtered_hits.append(filtered_sample)
        filtered_labels.append(filtered_lbl)

    all_lens = [sample.shape[0] for sample in filtered_hits]
    print('Avg. event size (nr. hits):', sum(all_lens)/len(all_lens))

    # Put padding back on (up to largest event)
    max_len = max(all_lens)
    padded_hits = np.zeros((len(filtered_hits), max_len, hits.shape[2]))
    padded_labels = np.full((len(filtered_hits), max_len), -2)

    for i, sample in enumerate(filtered_hits):
        seq_len = sample.shape[0]
        padded_hits[i, :seq_len, :] = sample
        padded_labels[i, :seq_len] = filtered_labels[i]

    return padded_hits, padded_labels
