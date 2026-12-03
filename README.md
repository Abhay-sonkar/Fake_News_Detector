# Fake News Detection with Classical Machine Learning (WELFake)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abhay-sonkar/Fake_News_Detector/blob/main/Fake_news_detection_onlyMLclassic.ipynb)

A TF-IDF + Logistic Regression classifier that labels news articles as real or fake from their wording and style.

> **What this is, and what it is not.** The model learns writing-style and phrasing patterns present in one dataset. It does **not** check facts. Verifying a claim needs evidence retrieval, which this project does not do.

## Results

Final report on the held-out test set (9,552 articles). The test set was not used for model selection or tuning.

| Metric | Value |
|---|---|
| Accuracy | 0.9560 |
| Fake precision | 0.9466 |
| Fake recall | 0.9571 |
| Fake F1 | 0.9518 |
| ROC AUC | 0.9915 |

Confusion matrix (rows = actual, columns = predicted):

| | Pred real | Pred fake |
|---|---|---|
| **Actual real** | 4,985 | 234 |
| **Actual fake** | 186 | 4,147 |

Train versus validation versus test (tuned model):

| Split | Accuracy | Fake F1 | ROC AUC |
|---|---|---|---|
| Training | 0.9897 | 0.9887 | 0.9993 |
| Validation | 0.9563 | 0.9523 | 0.9914 |
| Test | 0.9560 | 0.9518 | 0.9915 |

**Read the limitations below before trusting these numbers.**

## Pipeline

| Step | What was done |
|---|---|
| 1. Load | WELFake, 72,134 articles, read from Hugging Face and cached to Google Drive |
| 2. Audit | 558 missing titles, 39 missing texts, 9,415 duplicate texts |
| 3. Clean | Removed source markers (Reuters dateline, URLs, @handles, photo-credit tags, publisher names). Dropped empty rows, rows whose duplicates carry conflicting labels, and exact duplicates: 72,134 -> 63,676 articles |
| 4. Split | Stratified 70 / 15 / 15: 44,573 train, 9,551 validation, 9,552 test |
| 5. Compare | Five models on the validation set (table below) |
| 6. Tune | Regularisation strength `C` of Logistic Regression, 5-fold cross-validation on the training set. Best `C` = 5.0, CV F1 = 0.9501 |
| 7. Evaluate | Test-set report, ROC curve, top coefficients, stress diagnostics |
| 8. Save | One pipeline (cleaner -> TF-IDF -> classifier) saved with `joblib` |

TF-IDF settings: English stop words, 1-2 grams, `min_df=5`, `max_df=0.8`, 50,000 features, sublinear term frequency. The vectoriser is fitted inside the pipeline on training data only.

### Model comparison (validation set)

| Model | Accuracy | Precision (fake) | Recall (fake) | F1 (fake) |
|---|---|---|---|---|
| Linear SVM | 0.9576 | 0.9480 | 0.9592 | 0.9535 |
| Passive Aggressive | 0.9529 | 0.9491 | 0.9469 | 0.9480 |
| Logistic Regression | 0.9467 | 0.9318 | 0.9522 | 0.9419 |
| Multinomial Naive Bayes | 0.8878 | 0.8616 | 0.8966 | 0.8788 |
| Dummy (most frequent) | 0.5463 | 0.0000 | 0.0000 | 0.0000 |

Logistic Regression was chosen as the final model because it gives probabilities and readable coefficients. At default settings Linear SVM scored about 1.2 F1 points higher on validation.

## Known limitations

1. **Label mapping.** The dataset card says 0 = fake and 1 = real. Reading sampled headlines from this file shows the opposite (label 1 looks sensational and blog-style, label 0 looks like Reuters / New York Times style), so this project treats **1 = fake**. This was checked by reading samples, and it matches the authors' published class counts (37,106 fake, 35,028 real) against the label counts in the file (37,106 rows labelled 1).
2. **Source and time clues remain.** The top-weighted features still include weekday names, "october", "november 2016", "flickr", "photo", "twitter", "video" and "hillary". These reflect where and when articles were published, not whether they are true. WELFake merges four source datasets (Kaggle, McIntire, Reuters, BuzzFeed Political). The test score therefore likely overstates performance on news from other sources or other periods. No outside benchmark has been validated.
3. **Short text is unreliable.** The model was trained on full articles.

   | Words kept | Test F1 |
   |---|---|
   | 20 | 0.7336 |
   | 50 | 0.8359 |
   | 100 | 0.8792 |
   | 250 | 0.9156 |
   | Full article | 0.9518 |

   An empty input receives a fake probability of 0.8236.
4. **Cleaning is not airtight.** Terms such as "https" and "pic twitter" still appear among the top features.
5. **Demo samples are hand-written** in the style the model learned. They illustrate the interface and are not evidence of accuracy.
6. **Tuning range.** The best `C` (5.0) was the largest value searched; larger values were not tried.
7. **Moderate overfitting.** Training F1 is 0.9887 against 0.9523 on validation. Validation and test agree (0.9523 and 0.9518), so this is the model memorising training details, not a data leak. A weakly regularised model (`C` = 5.0, the edge of the search) should be tuned over a wider range.

## Run it

1. Open `Fake_news_detection_onlyMLclassic.ipynb` in Google Colab (badge above).
2. Run all cells. The notebook mounts Google Drive, downloads WELFake on the first run and caches it in `MyDrive/fake-news-project-final`.
3. Cell 11 saves the trained pipeline to `models/fake_news_logreg_final.joblib` in that folder. The data and model files are not stored in this repository.

Dependencies are listed in `requirements.txt`. Pin the versions from your own environment if you need exact reproduction, because a saved scikit-learn model should be loaded with the same version that created it.

## Dataset and citation

- Verma, P. K., Agrawal, P., Amorim, I., Prodan, R. "WELFake: Word Embedding Over Linguistic Features for Fake News Detection." *IEEE Transactions on Computational Social Systems*, 2021. doi:10.1109/TCSS.2021.3068519
- Data: WELFake, published on Zenodo (https://doi.org/10.5281/zenodo.4561253) and on Kaggle as "Fake News Classification" by Saurabh Shahane. The notebook loads it from a Hugging Face copy (`davanstrien/WELFake`) and caches it in Google Drive. Check the licence on the Zenodo page. The dataset is not stored in this repository.

## Possible next steps

- Test on full articles from publishers that are not in WELFake.
- Add evidence retrieval so claims are checked against sources.
- Compare against a transformer model.

## Author

Abhay, B.Tech IT, IIIT Sonepat
