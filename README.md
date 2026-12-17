# SMS spam classification

**Narges Kouhestani** · Language and Speech Processing · Shahid Bahonar University of Kerman

How often does an SMS filter miss spam or flag legitimate messages? This course project explores how the width of a neural classifier influences that trade-off.

## Original experiment

I converted each message into a 512-dimensional vector with the [Universal Sentence Encoder](https://tfhub.dev/google/universal-sentence-encoder/4) and trained a Keras classifier with two 16-unit hidden layers.

| Original baseline | Recorded result |
| --- | ---: |
| Test messages | 1,393 |
| Spam messages | 186 |
| Accuracy at the default threshold | 96.84% |
| ROC-AUC | 0.986 |

Only about 13% of the test messages were spam. A filter that lets every message through would still be about 87% accurate. Spam recall measures how many spam messages the filter catches, while precision measures how often a flagged message really is spam.

## Revised evaluation

Some original experiments reused test data for validation and threshold selection. Treat those comparisons as exploratory. The [revised notebook](sms_spam_classification.ipynb) removes duplicate cleaned messages and texts with conflicting labels, then creates stratified training, validation and test splits (60/15/25%). It compares 16 and 64 units per hidden layer using validation spam F1 at a fixed threshold of 0.5.

The table above comes from the original coursework. The revised workflow has different splits and has not been run here. Its results will differ. A fresh external dataset would provide a stronger independent check.

## Run locally

1. Use Python 3.10 in a fresh environment. Extract the project and open a terminal in its folder.
2. Obtain the [SMS text message dataset on Kaggle](https://www.kaggle.com/datasets/team-ai/spam-text-message-classification). The original file was named `SPAM text message 20170820 - Data.csv`. Save a copy as `spam.csv` beside the notebook. It needs columns `Category` (ham/spam) and `Message`. Raw messages are not included.
3. Install dependencies and open the notebook.

```bash
python -m pip install -r requirements.txt
python -m notebook sms_spam_classification.ipynb
```

Run the cells in order. The first run downloads NLTK stopwords and the pretrained encoder. The suggested environment has not been tested end to end.

## Next experiment

Compare raw messages with stemmed text on the same splits to see whether removing word endings and stopwords affects spam recall.
