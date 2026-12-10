# Compact Transformers for Signal/Background Classification
This repository contains the code associated with the "Compact Transformer Models for Muon Hit Filtering" paper found here: https://arxiv.org/html/2612.07334v1 
It contains: the model definition, its training, and model evaluation for hit-level AUC and event-level background rejection and signal efficiency metrics, as well as the distance-based attention mask as a custom `keras` layer and auxiliary files for obtaining station-level hits from the full sector-level event and a custom hybrid loss implementation.

The reported model from the paper obtains 98% signal efficiency and 99% background rejection at model score threshold of 0.1.

## Training
Every station of the sector (3: inner, middle, outer) gets a model trained specifically for it. Use the `src/train.py` script for that.

Usage:  
`python train.py --data-path DATA_PATH --station-index {0,2,4} [--output-model-name OUTPUT_MODEL_NAME] [--use-dist-mask] [--use-loc-enc]`

Example for a model trained on the inner station hits and utilizing distance-based attention masking:  
`python train.py --data-path data/sample_dataset.npz --station-index 0 --output-model-name distmask_transformer --use-dist-mask`

## Evaluation
Evaluation is done once all 3 models for each station are trained. Use the `src/test.py` script for that.

Usage:  
`python test.py --data-path DATA_PATH [--model-name MODEL_NAME] [--use-dist-mask] [--use-loc-enc]`

Example for the 3 models trained with both distance masking and location encoding enabled:  
`python test.py --data-path data/sample_dataset.npz --model-name distmask_locenc_transformer --use-dist-mask --use-loc-enc`


# Author
Nadezhda Dobreva  
`nadezhda.dobreva@cern.ch`
