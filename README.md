# Clinical Text Classification with GenAI-Assisted Labeling

A project demonstrating applied machine learning, SQL based error analysis, and GenAI assisted labeling workflows on real clinical text data.

## Objective
Predict medical specialty from clinical transcription notes, while exploring where a traditional ML model and an LLM agree or disagree, and what that reveals about labeling ambiguity in clinical data.

## Dataset
[MTSamples](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions), a public dataset of real, anonymized medical transcription notes. Filtered to the 6 largest specialty categories (Surgery, Cardiovascular/Pulmonary, Orthopedic, Radiology, Gastroenterology, Neurology), resulting in 2534 usable notes.

## Approach
1. Cleaned and filtered dataset to 6 target specialties
2. Split into train/test sets (80/20, stratified)
3. TF-IDF vectorization of transcription text
4. Trained a Logistic Regression classifier
5. Evaluated with precision, recall, F1-score, and confusion matrix
6. Analyzed overfitting by comparing train vs test accuracy
7. Loaded results into SQLite and ran SQL queries for per-specialty error analysis
8. Manually compared LLM based pre-labeling against the ML model and true labels on a 20 note sample

## Key Results
- Test accuracy: 49.5% (vs 70.5% train accuracy, indicating overfitting)
- Surgery had the highest recall (0.71) due to largest sample size, while Orthopedic had the lowest (0.21), reflecting significant class imbalance
- Most common confusion: Orthopedic misclassified as Surgery (46 of 71 cases), due to overlapping surgical terminology
- On a 20 note LLM comparison sample, the LLM achieved 63.2% accuracy vs 55% for the ML model, and correctly abstained on one note with insufficient evidence rather than forcing a guess

## Key Takeaway
Neither approach was reliably accurate alone. The ML model had no way to express uncertainty, while the LLM could flag ambiguous notes but showed its own systematic bias on category boundaries not explicitly defined in the labeling scheme (e.g., GI surgical procedures). This highlights why explicit, well documented labeling guidelines matter for building consistent, ML ready clinical datasets.

## Tools
Python, pandas, scikit-learn, matplotlib, seaborn, SQLite, Google Gemini (for LLM-assisted labeling comparison)

## Files
- `clinical_text_classification.ipynb` — full analysis notebook
- `mtsamples.csv` — source dataset
- `llm_labeling_comparison.csv` — manual LLM comparison results
- `classification_results.db` — SQLite database with prediction results