# SMS Filter Lab

**How often would a spam filter interrupt a normal conversation?** In my three-class SMS project, a pair of linear SVMs flagged **1 of 1,199 normal messages** on validation. The same decision rule caught **278 of 294** spam or phishing messages.

[Open the live demo](https://yirenyinjiuzui.github.io/sms-classification/) · [Explore the errors](#explore-the-errors) · [Compare models](#compare-models) · [Reproduce the results](#reproduce-the-results)

![Validation dashboard showing 278 warnings, 16 misses, the confusion matrix and model comparison](preview.png)

## Explore the errors

Switch from **Any warning** to **Exact type** and select the cell for spam predicted as phishing. The viewer uses aggregate validation counts only.

For offline use, [download the ZIP](https://codeload.github.com/yirenyinjiuzui/sms-classification/zip/refs/heads/main), extract it and open `explore.html` in a browser. Both versions support English and Chinese.

| Actual ↓ / predicted → | Normal | Spam | Phishing |
| --- | ---: | ---: | ---: |
| Normal | 1,198 | 1 | 0 |
| Spam | 15 | 100 | 11 |
| Phishing | 1 | 16 | 151 |

Of the **44 three-class errors**, one would interrupt a normal conversation, 16 would miss a warning and 27 would give the wrong reason for a warning. Here, a prediction of spam or phishing triggers a warning. The demo displays the results without classifying new messages.

- **Warning recall** was 278 / 294 = **94.56%**. This includes 11 spam messages called phishing and 16 phishing messages called spam.
- **Exact subtype accuracy among unwanted texts** was 251 / 294 = **85.37%**. Only the 100 correct spam labels and 151 correct phishing labels count.
- **Balanced accuracy** was **89.72%**, the mean of recall for normal (99.92%), spam (79.37%) and phishing (89.88%) messages. Overall accuracy was 97.05% because normal messages dominated the split.

## Compare models

I used 2,985 training messages and 1,493 validation messages. The initial screen crossed four TF-IDF representations with LinearSVC, logistic regression and ComplementNB. The strongest word model scored 87.10% balanced accuracy. The strongest character model scored 89.46%. Character fragments retain punctuation, partial words and digit patterns in short texts.

I then tuned the regularization parameter C over 1, 4 and 8 using three stratified training folds. Each fold fit its own vocabulary and inverse document frequencies.

| Validation model | C | Balanced accuracy | False alarms | Missed warnings |
| --- | ---: | ---: | ---: | ---: |
| Character 1–6, uniform weights | 8 | 89.43% | 2 | 17 |
| Character 2–6, uniform weights (control) | 1 | 87.11% | 2 | 26 |
| Character 2–6, balanced weights | 1 | 88.37% | 2 | 20 |
| First and third models combined | 8 and 1 | **89.72%** | **1** | **16** |

For each model and class, I divided its decision margin by its standard deviation across validation messages plus 1e-9. I summed the two scaled scores and selected the class with the highest total. These scores have no probability interpretation.

**The trade-off is small.** The ensemble gained 0.29 percentage points over its stronger component. The single character 1–6 baseline at C = 4 also produced one false alarm and missed only one more warning than the ensemble. I would compare both on fresh data before taking on the second model.

## Check for repeated messages

I added a split-overlap check for this portfolio edition. One validation text exactly matched training text. Lowercasing, trimming and collapsing whitespace brought the total to **27** matches (8 spam and 19 phishing). Toggle **Exclude 27 training matches** to rescore the remaining 1,466 fixed predictions. Balanced accuracy becomes **90.28%** and all 16 missed warnings remain.

The matching messages and the 27 subtype errors are different groups. Only **six** messages belong to both. This subset check keeps the original scale factors and fitted models. Validation informed the model choice and score scaling, so neither result estimates independent test performance.

## Reproduce the results

With Python 3.10+ and the standard library, run these commands in the extracted directory.

```sh
python report.py
python -m unittest -v test_report
python build.py --out local.html
```

[report.py](report.py) reads [counts.csv](counts.csv) and [cv.csv](cv.csv). Each count row records the actual label and the numbers predicted in each class. The `unseen` subset excludes normalized training matches. The three fold scores per C come from training alone. [build.py](build.py) uses these summaries and [viewer.html](viewer.html) to rebuild the study viewer. Choose a fresh output path for each build.

## Run the comparison on your data

The optional [training script](train.py) accepts two UTF-8 CSVs with the header `text,label`. Labels are `normal`, `spam` and `smishing` (SMS phishing). Quote text containing commas. Use only data you can process locally and keep private files outside the repository.

Provide distinct training and validation splits. Use at least three training rows per class, enough repeated vocabulary for TF-IDF within every fold, and at least one validation row per class after excluding repeats. I tested the optional training workflow on Python 3.13.5 with NumPy 2.3.4 and scikit-learn 1.8.0.

```sh
python -m pip install numpy==2.3.4 scikit-learn==1.8.0
python -m unittest -v test_train
python train.py ../train.csv ../validation.csv --out private/run
python report.py --data private/run
```

The training command writes only two aggregate tables into a new directory. The high-level procedure matches my original individual study. The portfolio replay checked all 12 baseline scores, 18 fold scores and the ensemble matrix against the saved results. The public package omits message text, fitted vocabularies, weights, individual predictions, test labels and coursework files. The included viewer is for exploring aggregate results. It does not classify new messages.

I used Codex to prepare this edition, including the replay scripts, overlap check, viewer and tests.
