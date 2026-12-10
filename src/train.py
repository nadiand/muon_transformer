import argparse
import time
import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf
import keras
from keras import Model, Input
from keras.layers import Dense, Embedding, Add, MultiHeadAttention, LayerNormalization, Dropout
from keras.callbacks import EarlyStopping, ModelCheckpoint

from custom_masked_metrics import masked_accuracy, masked_hybrid_loss
from split_station import get_station_data_tube
from distance_mask import DistanceAttnMask


PADDING_VALUE = -2
NR_LAYERS = {0: 8, 2: 6, 4: 6}
NR_TUBES = {0: 216, 2: 336, 4: 432}


def create_transformer_model(input_shape, labels_shape, max_layer_nr, max_tube_nr):
    inputs = Input(shape=input_shape, name="input") # commented out when there is no input
    layer_ids = Input(shape=(input_shape[0],), dtype='int32', name="layer_id")
    tube_ids = Input(shape=(input_shape[0],), dtype='int32', name="tube_id")
    if USE_DIST_MASK:
        valid_mask = Input(shape=(input_shape[0],), dtype='bool', name="valid_mask")
    else:
        valid_mask = Input(shape=(1,input_shape[0]), dtype='bool', name="padding_mask")
        attn_mask = valid_mask
    intermid_dim = 16

    x = Dense(intermid_dim)(inputs)

    if USE_LOC_ENC:
        # Learnable positional encoding
        layer_emb = Embedding(input_dim=max_layer_nr, output_dim=intermid_dim)(layer_ids)
        tube_emb = Embedding(input_dim=max_tube_nr, output_dim=intermid_dim)(tube_ids)
        pos_encoding = Add()([layer_emb, tube_emb])
        x = Add()([x, pos_encoding])

    residual = x
    hidden_dim = x.shape[-1]

    # Make the distance based mask
    if USE_DIST_MASK:
        attn_mask = DistanceAttnMask(max_dist=3)([layer_ids, tube_ids, valid_mask])

    # Transformer encoder single layer
    num_heads = 2
    x = MultiHeadAttention(num_heads=num_heads, key_dim=int(hidden_dim // num_heads), dropout=0.1, \
                            name="self_attention_layer")(query=x, value=x, attention_mask=attn_mask)
    x = Dropout(rate=0.1, name="self_attention_dropout")(x)
    x = x + residual
    x = LayerNormalization(epsilon=1e-05, name="self_attention_layer_norm")(x)

    residual = x
    x = Dense(intermid_dim, activation="relu", name="feedforward_intermediate_dense")(x)
    x = Dense(hidden_dim, name="feedforward_output_dense")(x)
    x = Dropout(rate=0.1, name="feedforward_dropout")(x)
    x = x + residual
    x = LayerNormalization(epsilon=1e-05, name="feedforward_layer_norm")(x)

    x = Dense(labels_shape, activation='sigmoid')(x)

    if USE_DIST_MASK or USE_LOC_ENC:
        model = Model(inputs=[inputs, layer_ids, tube_ids, valid_mask], outputs=x)
    else:
        model = Model(inputs=[inputs, valid_mask], outputs=x)
    return model


def normalize_data(hits, means=None, stds=None):
    valid_mask = np.any(hits != 0, axis=-1)

    if means is None:
        valid_tokens = np.vstack([hits[i][valid_mask[i]] for i in range(len(hits))])
        means = valid_tokens.mean(axis=0)
        stds = valid_tokens.std(axis=0)

    norm_hits = np.copy(hits)
    for i in range(len(hits)):
        mask = valid_mask[i][:, None]  # (seq_len, 1)
        norm_hits[i] = np.where(mask, (hits[i] - means) / stds, hits[i])  # leave padding unchanged

    return norm_hits, means, stds

def prepare_data(input_file):
    data = np.load(input_file, allow_pickle=True)
    labels = data['labels']
    hits = data['layer_tube']
    hits = hits[:,:,:3]

    hits, labels = get_station_data_tube(hits, labels, STATION_INDEX)

    # Split into train/val/test
    X_train_full, X_test, y_train_full, y_test, tdc_train_full, tdc_test = train_test_split(hits, labels, tdc_counts, test_size=0.15, random_state=42)
    X_train, X_val, y_train, y_val, tdc_train, tdc_val = train_test_split(X_train_full, y_train_full, tdc_train_full, test_size=0.15, random_state=42)
    print(f"Train shape: {X_train.shape}, {y_train.shape}")
    print(f"Val shape: {X_val.shape}, {y_val.shape}")

    y_train = np.expand_dims(y_train, axis=-1)
    y_val = np.expand_dims(y_val, axis=-1)
    # X_test and y_test to be used in the test.py file as a hold-out set for evaluation

    return X_train, X_val, y_train, y_val

def train(data_path, output_model_name):
    # Load station-specific data and do train/val split
    X_train, X_val, y_train, y_val = prepare_data(data_path)
    input_shape = (None, X_train.shape[2])
    labels_shape = 1 # label (0 or 1) per hit
    print("input_shape = ", input_shape)
    print("labels_shape = ", labels_shape)

    # Normalize inputs
    norm_data, means, stds = normalize_data(X_train)
    print("train mean and std", means, stds)
    np.savez(f"norm_data_station{STATION_INDEX}.npz", means=means, stds=stds)
    X_norm = np.array(norm_data)
    layer_ids_train, tube_ids_train = X_train[:,:,0], X_train[:,:,1]

    norm_data_val, _, _ = normalize_data(X_val, means, stds)
    X_norm_val = np.array(norm_data_val)
    layer_ids_val, tube_ids_val = X_val[:,:,0], X_val[:,:,1]

    # Padding mask
    padding_mask = (y_train[:, :, 0] != PADDING_VALUE)
    val_padding_mask = (y_val[:, :, 0] != PADDING_VALUE)

    # Ensuring for each station the layer IDs fall within [0, max_nr_layers_in_station]
    if STATION_INDEX == 2:
        layer_ids_train[padding_mask] -= 8
        layer_ids_val[val_padding_mask] -= 8
    elif STATION_INDEX == 4:
        layer_ids_train[padding_mask] -= 14
        layer_ids_val[val_padding_mask] -= 14

    if not USE_DIST_MASK:
        padding_mask = tf.expand_dims(padding_mask, axis=1)
        val_padding_mask = tf.expand_dims(val_padding_mask, axis=1)

    # Create model
    model = create_transformer_model(input_shape, labels_shape, NR_LAYERS[STATION_INDEX], NR_TUBES[STATION_INDEX])
    model.compile(optimizer=keras.optimizers.AdamW(learning_rate=0.001), loss=masked_hybrid_loss, metrics=[masked_accuracy])
    model.summary()

    # Checkpoints
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, verbose=0, mode='min', restore_best_weights=True,)
    mcp_save = ModelCheckpoint(output_model_name, save_best_only=True, monitor='val_loss', mode='min')

    # Training
    if not USE_DIST_MASK and not USE_LOC_ENC:
        inputs = [X_norm, padding_mask]
        val_inputs = [X_norm_val, val_padding_mask]
    else:
        inputs = [X_norm, layer_ids_train, tube_ids_train, padding_mask]
        val_inputs = [X_norm_val, layer_ids_val, tube_ids_val, val_padding_mask]

    print("starting training")
    start_train = time.time()
    history = model.fit(inputs,
                        y_train,
                        epochs=100,
                        verbose=1,
                        batch_size=64,
                        validation_data=(val_inputs, y_val),
                        callbacks=[mcp_save, early_stopping])
    end_train = time.time()
    print(f"Training took {end_train-start_train}s")

    # Bookkeeping
    model.save(output_model_name)
    print(f"Model saved to {output_model_name}")


def parse_arguments():
    ap = argparse.ArgumentParser(description="Training of a Transformer model for muon hit identification")
    ap.add_argument("--data-path", required=True, help="Path to dataset npz")
    ap.add_argument("--station-index", required=True, type=int, choices=[0, 2, 4], help="Station to train model for; 0 = inner, 2 = middle, 4 = outer")
    ap.add_argument("--output-model-name", default="transformer_muon_filter", help="Name of trained model to save")
    ap.add_argument("--use-dist-mask", action="store_true", help="Enable distance masking")
    ap.add_argument("--use-loc-enc", action="store_true", help="Enable location encoding")
    args = ap.parse_args()
    return args

if __name__ == "__main__":
    args = parse_arguments()
    global USE_DIST_MASK, USE_LOC_ENC, STATION_INDEX
    USE_DIST_MASK = args.use_dist_mask
    USE_LOC_ENC = args.use_loc_enc
    STATION_INDEX = args.station_index
    print(USE_DIST_MASK, USE_LOC_ENC, STATION_INDEX)

    model_name = f"{args.output_model_name}_station{STATION_INDEX}.keras"
    train(data_path=args.data_path, output_model_name=model_name)
