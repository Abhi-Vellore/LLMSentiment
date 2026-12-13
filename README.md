# Large Language Models Performance on Sentiment Analysis: A Comparative Study
## Author: Abhi Vellore

Project completed for: SML 310: Research Projects in Data Science

Overview:
This project utilizes Large Language Models (LLMs), including GPT-3.5, GPT-4.0, and LLaMA-7B for sentiment analysis across 3 datasets. The goal is to evaluate and compare their efficacy in understanding and predicting sentiment within various contexts.

## Development setup

Install dependencies into a virtual environment, then install the non-pickle
NLTK tokenizer data and stopwords:

```sh
python -m pip install -r requirements.txt
python -m nltk.downloader punkt_tab stopwords
python -m unittest discover -s tests -v
```

Run the notebook from `src/` so its relative dataset paths resolve correctly.
Preprocessing reuses installed NLTK resources and downloads only missing ones.
NLTK enforces its downloader security checks; if a managed proxy prevents a
download, provision verified resources in `NLTK_DATA` through your environment
setup instead of disabling those checks.
