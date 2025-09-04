# Quantifying Love: A Data-Driven Analysis of the Many Names of Love in Arabic Poetry

This is the source code used for the Quantifying Love project on my blog. You can read the blog post, [Quantifying Love](https://quantifiedcuriosities.com/posts/arabic-love-word-analysis/) to learn more about the project.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/eliemaalouly/arabic-love-word-analysis.git
cd arabic-love-word-analysis
```

### 2. Create the Conda Environment

```bash
conda env create -f environment.yml
conda activate arabic-love-word-analysis
```

### 3. Install Camel Tools Data

This project uses [CAMeL Tools](https://github.com/CAMeL-Lab/camel_tools)’ morphology, disambiguation, and sentiment analysis models. Install them with:

```bash
camel_data -i morphology-db-msa-r13
camel_data -i disambig-mle-calima-msa-r13
camel_data -i sentiment-analysis-arabert
```

## Usage

You can just use the data that is already available in the `data` folder for analysis.

You can check out the Jupyter notebook I used for the analysis in the `notebooks` folder:

```bash
jupyter-lab notebooks/how_deep_is_your_love.ipynb
```

Or you can run the pipeline to download the raw poetry data and extract love words by running [what_is_love.py](./what_is_love.py):

```bash
python what_is_love.py
```

## Disclaimer

Keep in mind that the data I provided and that was used in the analysis was extracted in August 2025. If you run the maine python file again, it might download an updated version of the raw dataset. In that case, you might get different data. The analysis in the blog post is based on the data available at that time (included in the `data` folder). If you want to reproduce the analysis, please use the data provided.