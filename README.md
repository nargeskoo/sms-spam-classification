# SMS spam classification

**Narges Kouhestani** · Language and Speech Processing · Shahid Bahonar University of Kerman

How often does a spam filter miss unwanted messages or flag legitimate ones? This project compares two neural classifiers using 512-dimensional [Universal Sentence Encoder](https://tfhub.dev/google/universal-sentence-encoder/4) embeddings.

[Open the notebook](sms_spam_classification.ipynb) · [Get the dataset](https://www.kaggle.com/datasets/team-ai/spam-text-message-classification)

## Test results

The selected model caught **139 of 158 spam messages** and incorrectly flagged **14 of 1,121 legitimate messages** in the Google Colab run. The decision threshold was 0.5.

| Metric | Result |
| --- | ---: |
| Overall accuracy | 97.42% |
| Spam precision | 90.85% |
| Spam recall | 87.97% |
| Spam F1 | 0.8939 |
| ROC-AUC | 0.9840 |
| Average precision | 0.9507 |

### Confusion matrix

| Actual class | Predicted legitimate | Predicted spam |
| --- | ---: | ---: |
| Legitimate | 1,107 | 14 |
| Spam | 19 | 139 |

Only 158 of 1,279 test messages were spam. A filter that labelled every message legitimate would achieve 87.65% accuracy while missing all spam. The selected model missed 19 spam messages.

## Experiment design

1. Start with 5,572 SMS messages (4,825 legitimate and 747 spam). Lowercase text, remove punctuation and English stopwords, and apply Porter stemming.
2. Exclude empty texts and cleaned texts with conflicting labels. Keep one example per distinct cleaned text.
3. Create stratified training, validation and test splits of approximately 60%, 15% and 25% with seed 42.
4. Encode messages with a frozen Universal Sentence Encoder v4. Train two Keras networks with two ReLU hidden layers each, using either 16 or 64 units per layer. Both use a sigmoid output, RMSprop and binary cross-entropy for 10 epochs with batches of 32.
5. Select the width by validation spam F1. The **16-unit** configuration was selected for test evaluation.

## Run in Google Colab

1. Open the notebook in Colab. Download the dataset linked above and extract the CSV with Category and Message columns. Rename it spam.csv and upload it to session storage.
2. If TensorFlow Hub is missing, run the following in a cell before the imports.

```python
%pip install tensorflow-hub
```

3. Run all cells in order. The first run downloads NLTK stopwords and the sentence encoder. Results can vary with hardware and library versions.

For local setup, use Python 3.10 in a fresh environment, place spam.csv beside the notebook and run:

```bash
python -m pip install -r requirements.txt
python -m notebook sms_spam_classification.ipynb
```

## Interpretation

The original coursework baseline recorded 96.84% accuracy and 0.986 ROC-AUC on 1,393 test messages. Some exploratory comparisons reused that test split. The revised run uses deduplication and separate validation data, so the two scores cannot establish an improvement on the same examples. An independent collection of newer messages would help assess generalisation.
