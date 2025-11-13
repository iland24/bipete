## Bi-Positional Embedding Transformer Encoder (BiPETE)
BiPETE is a transformer-based single-disease classifier that integrates absolute and relative positional encodings to capture visit-level temporality in structured longitudinal EHR data. BiPETE does not employ pretraining and is trained solely for binary disease prediction.

**This repo provides the Jupyter Notebooks to run**
1. K-fold cross validation
2. Integrated Gradients Token-level Attribution

The bipete_n_fold_cv.ipynb notebook requires 3 files to run:
1. `bipete.py`
    - model class
2. `bipete_trainer.py`
    - model trainer class
3. `ehr_data.csv`
    Column Description
    - person_id (int): Unique de-identified patient identifier.
    - input_codes (str): Semicolon-separated EHR codes.
    - segment_ids (str): Semicolon-separated visit indices.
    - n_days_from_last_visit (str): Semicolon-separated days-ago indices.
    - label (int): Binary indicator (ASUD:1, Non-ASUD:0).

The cross-validation notebook saves the trained BiPETE models, which are required to run the test procedures and the feat_attrib_IG.ipynb notebook.

### BiPETE Input and Architecture
<div style="text-align: center;">
<img src="fig1.png" width="700"/>
</div>

## Dependencies
```
datasets                 3.6.0
transformers             4.52.4
torch                    2.7.0+cu118
torchaudio               2.7.0+cu118
torchvision              0.22.0+cu118
captum                   0.8.0
pandas
numpy
tqdm
```

Additional details and a demonstration of BiPETE for the Alcohol and Substance Use Disorder (ASUD) risk prediction task are presented in the following preprint: https://arxiv.org/abs/2511.04998