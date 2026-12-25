# IMDB Sentiment Analysis — Deep Learning PR 5

A binary text-classification project that predicts whether an IMDB movie review is **positive** or **negative**. The notebook compares an ANN baseline with SimpleRNN, LSTM, Stacked LSTM and GRU models using TensorFlow/Keras.

> **Visual refresh:** the charts, plot assets and notebook-embedded figures use a consistent warm-white and crimson theme. The original project tasks, model workflow, reported metrics and executed notebook outputs are retained.

## Project files

- `DL_PR5.ipynb` — complete notebook with code, explanations, tables, charts and saved cell outputs.
- `DL_PR5.html` — HTML export included from the original project.
- `plots/` — chart images used in the notebook and this README.
- `requirements.txt` — Python dependencies.

## Dataset

Download the [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) and place `IMDB Dataset.csv` beside the notebook. The dataset is not bundled in this ZIP.

**Research reference:** Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, A. (2011). *Learning Word Vectors for Sentiment Analysis.* Proceedings of ACL-HLT 2011.

## Workflow

1. Load the 50,000 reviews and inspect class balance and missing values.
2. Remove 418 duplicate reviews before splitting (49,582 unique rows remain).
3. Clean text by lowercasing, removing HTML tags and retaining letters and apostrophes. Stop words are retained so words such as `not` and `never` remain meaningful.
4. Create a stratified 80/20 train/test split.
5. Fit the tokenizer on training text only, with a 10,000-word vocabulary and an OOV token.
6. Pre-pad and pre-truncate sequences to 200 tokens.
7. Train and compare ANN, SimpleRNN, LSTM, Stacked LSTM and GRU architectures.
8. Evaluate classification metrics, ROC-AUC, gradient flow, review-length effects and custom sentence predictions.

### Review length

![Review length distribution](plots/length_distribution.png)

The sequence length is capped at 200 tokens to keep CPU training practical. This is below the 90th–95th percentile of review lengths, so some long reviews are truncated.

## Model overview

| Model | Main idea | Project observation |
|---|---|---|
| ANN baseline | Processes the encoded review without recurrent sequence updates | Outperformed the SimpleRNN baseline in this run |
| SimpleRNN | Updates one hidden state as tokens are read | Lowest recurrent-model test accuracy; less stable training |
| LSTM | Uses forget, input and output gates plus a cell state | Strong performance and best precision |
| Stacked LSTM | Adds a second LSTM layer | Higher complexity did not improve overall accuracy |
| GRU | Uses update and reset gates with a single state | Best overall accuracy, F1 and ROC-AUC in this run |

## Visual analysis

### Recurrent model training

![Training curves](plots/training_curves_rnn_lstm_gru.png)

### Gradient flow

![Gradient norms](plots/gradient_norms_all_cells.png)

The gradient comparison is interpreted by curve shape as well as magnitude. The SimpleRNN curve is more irregular, while the gated cells show a steadier decay in this run. Absolute gradient magnitudes across separately trained models should not be treated as a direct ranking of memory quality.

### ROC performance

![ROC curves](plots/roc_curves.png)

### Accuracy by review length

![Accuracy by review length](plots/accuracy_by_length.png)

### Hidden-unit sensitivity

![Hidden unit sensitivity](plots/hidden_unit_sensitivity.png)

### Additional diagnostics

| Diagnostic | Plot |
|---|---|
| Manual SimpleRNN forward pass | `plots/rnn_forward_heatmap.png` |
| Training and validation curves for LSTM | `plots/training_curves_lstm.png` |
| Training curves for SimpleRNN | `plots/training_curves_simplernn.png` |
| Gradient norms — SimpleRNN | `plots/gradient_norm_simplernn.png` |
| Gradient norms — LSTM vs SimpleRNN | `plots/gradient_norm_lstm_vs_simplernn.png` |
| Gradient clipping experiment | `plots/exploding_gradients_clipping.png` |
| Accuracy vs sequence length | `plots/accuracy_vs_sequence_length.png` |
| Confusion matrices | `plots/confusion_matrix_simplernn.png`, `plots/confusion_matrix_lstm.png`, `plots/confusion_matrix_gru.png`, `plots/confusion_matrix_stacked_lstm.png` |
| Model results table | `plots/results_table.png` |

## Results

The following are the recorded results from the supplied notebook. Training times are CPU-dependent and may vary between runs.

| Model | Parameters | Time / epoch (s) | Epochs | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ANN baseline | 729,729 | 8.7 | 5 | 0.8530 | 0.8552 | 0.8511 | 0.8532 | 0.9299 |
| SimpleRNN | 326,273 | 30.7 | 4 | 0.8217 | 0.8362 | 0.8019 | 0.8187 | 0.8911 |
| LSTM | 344,897 | 68.7 | 6 | 0.8791 | **0.8790** | 0.8802 | 0.8796 | 0.9462 |
| Stacked LSTM | 357,281 | 88.5 | 7 | 0.8744 | 0.8532 | **0.9054** | 0.8785 | 0.9446 |
| GRU | 338,881 | 78.0 | 6 | **0.8798** | 0.8700 | 0.8941 | **0.8819** | **0.9470** |

## Conclusion

Based on the supplied run, **GRU is the recommended model**: it records the highest test accuracy (87.98%), F1 (0.8819) and ROC-AUC (0.9470), while using fewer recurrent-layer parameters than the LSTM. The difference from the single-layer LSTM is small, and the GRU was not faster per epoch on the recorded CPU run.

The custom-sentence tests also show limitations with negation, sarcasm, mixed sentiment and very short text. The embeddings are learned from this dataset rather than a pretrained language model, and reviews are processed in one direction with a 200-token limit.

## Run the notebook

```bash
pip install -r requirements.txt
jupyter notebook DL_PR5.ipynb
```

In Jupyter, choose **Kernel → Restart & Run All**. On Kaggle, attach the dataset and select an accelerator if available. Re-running the notebook may produce slightly different metrics because of training and hardware variation.

## Tools

Python · TensorFlow/Keras · scikit-learn · pandas · NumPy · Matplotlib · seaborn · Jupyter Notebook

## Video

Add the project video URL here when available.
