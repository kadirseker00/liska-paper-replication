# Raw data

The raw dataset is not redistributed here. Download **515K Hotel Reviews Data in Europe**
(J. Liu, Kaggle, licence CC0: Public Domain) from
<https://www.kaggle.com/datasets/jiashenliu/515k-hotel-reviews-data-in-europe>
and place `Hotel_Reviews.csv` in `data/score_evaluation/`.

The raw file is only needed to rebuild the corpus with notebook 01 and to run
`sensitivity_analysis.py`. All other steps run from the derived files in `outputs/`.

For `exp_hrast_validation.py`, download **Hotel Reviews: Aspects, Sentiments and Topics
(HRAST)** (Kaggle, licence CC BY-NC 4.0) from
<https://www.kaggle.com/datasets/costastziouvas/hotel-reviews-aspects-sentiments-and-topics>
and place `HRAST.csv` in `data/absa/`. The raw file is not redistributed here; the
sampled sentences and their labels are in `outputs/hrast_validation/` (CC BY-NC 4.0).
