import logging
import requests
import sys
import json
from pathlib import Path
import pandas as pd
from tqdm import tqdm


from camel_tools.morphology.database import MorphologyDB
from camel_tools.morphology.analyzer import Analyzer
from camel_tools.utils.dediac import dediac_ar
from camel_tools.utils.normalize import normalize_unicode, normalize_alef_ar

from camel_tools.disambig.mle import MLEDisambiguator
from camel_tools.tokenizers.word import simple_word_tokenize

from camel_tools.sentiment import SentimentAnalyzer


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

morph_db = MorphologyDB.builtin_db()
analyzer = Analyzer(morph_db)
sa = SentimentAnalyzer.pretrained()
mle = MLEDisambiguator.pretrained(top=100)
# Disambiguation score threshold
SCORE_THRESHOLD = 0.9

BASE_DIR = Path(__file__).resolve().parents[1]
DATASETS_DIR = BASE_DIR / "data" / "datasets"
GLOSS_DIR = BASE_DIR / "data" / "glossary"


def check_poetry_dataset():
    """Check if the Arabic poetry dataset exists."""
    persistent_id = "doi:10.7910/DVN/PJPWOY"
    metadata_url = "https://dataverse.harvard.edu/api/datasets/:persistentId"
    params = {"persistentId": persistent_id}

    response = requests.get(metadata_url, params=params)
    data = response.json()

    file_info = data['data']['latestVersion']['files'][0]
    file_id = file_info['dataFile']['id']
    filename = file_info['dataFile']['filename']

    final_path = DATASETS_DIR / filename
    temp_path = final_path.with_suffix(final_path.suffix + ".part")

    if final_path.exists():
        logger.info(f"Arabic poetry dataset exists: {final_path}")
    else:
        logger.info("Arabic poetry dataset not found.")
        download_url = f"https://dataverse.harvard.edu/api/access/datafile/{file_id}"
        chunk_size = 1024 * 1024

        with requests.get(download_url, stream=True) as r:
            r.raise_for_status()
            total_size = int(r.headers.get('content-length', 0))

            logger.info(f"Downloading {filename}...")
            with open(temp_path, 'wb') as f, tqdm(
                total=total_size, unit='B', unit_scale=True, desc=filename
            ) as progress_bar:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        progress_bar.update(len(chunk))

        temp_path.rename(final_path)
        logger.info(f"Downloaded: {final_path}")


def load_glossary():
    """Load the lexeme glossary from JSON file."""
    with open(GLOSS_DIR / "lexeme_gloss_config.json", "r", encoding="utf-8") as f:
        raw_glossary = json.load(f)

    glossary = {}
    for key, item in raw_glossary.items():
        glossary[key] = {
            "label": item["label"],
            "label_en": item["label_en"],
            "lemmas": {normalize_text(x) for x in item["lemmas"]},
            "prefixes": tuple(normalize_text(x) for x in item["prefixes"]),
            "inc": {x.lower().strip() for x in item["gloss_include"]},
        }

    return glossary


def normalize_text(s):
    """Normalize Arabic text."""
    if not s:
        return ''
    s = normalize_unicode(s)
    s = dediac_ar(s)
    s = normalize_alef_ar(s)
    # remove tatweel
    s = s.replace('\u0640', '')

    return s


def split_stemgloss(sg):
    """split and clean up terms from stemgloss like 'love;like'."""
    if not sg:
        return set()

    return {p.strip().lower().replace('_', ' ') for p in sg.split(';') if p.strip()}


def extract_love_words(text):
    """Finds the words of love if they match the lexeme and glossary loaded from the JSON file."""
    glossary = load_glossary()
    tokens = simple_word_tokenize(text)
    disambig = mle.disambiguate(tokens)

    results = []
    for i, (token, disambig_word) in enumerate(zip(tokens, disambig)):
        match_ar = None
        match_en = None

        if disambig_word.analyses:
            for analyses in disambig_word.analyses:
                if analyses.score < SCORE_THRESHOLD:
                    continue

                current = analyses.analysis

                # get word lexeme
                lex_ar = current.get('lex') or ''
                lem_norm = normalize_text(lex_ar)

                # get glossary terms
                stemgloss_terms = split_stemgloss(
                    current.get('stemgloss') or '')

                for fam_key, spec in glossary.items():
                    include_family = (lem_norm in spec["lemmas"]) or (
                        spec["prefixes"] and any(lem_norm.startswith(p)
                                                 for p in spec["prefixes"])
                    )
                    if include_family and not stemgloss_terms.isdisjoint(spec["inc"]):
                        match_ar = spec["label"]
                        match_en = spec["label_en"]
                        break

        if match_ar:
            results.append({'match_ar': match_ar, 'match_en': match_en})

    return results


def process_poems(df):
    """Loop over all verses of poems, extract love words if they exist and predict sentiment"""
    records = []
    words_found = 0

    for row in df.itertuples():
        logger.info(
            f"{words_found} words found. Now processing verse number {row.Index} out of {df.shape[0]}")
        first = getattr(row, "first_hemistich", None).strip()
        second = getattr(row, "second_hemistich", None).strip()
        verse = " ".join(x for x in (first, second) if x)

        matches = extract_love_words(verse)

        if matches:
            sentiment = sa.predict_sentence(verse)
            for match in matches:
                records.append({
                    "verse": verse,
                    "love_word_ar": match['match_ar'],
                    "love_word_en": match['match_en'],
                    "sentiment": sentiment,
                    "poem": getattr(row, "poem_title", None),
                    "era": getattr(row, "era", None),
                    "poet": getattr(row, "poet", None),
                    "gender": getattr(row, "gender", None),
                    "type_ar": getattr(row, "type_ar", None),
                    "type_en": getattr(row, "type_en", None),
                })
                words_found = words_found + 1

        logger.info(f"{int(row.Index / df.shape[0] * 100)}% complete")

    return pd.DataFrame.from_records(records)


def main():
    """Main function to extract words of love from Arabic poetry dataset."""
    logger.info("Checking if Arabic poetry dataset exists...")

    check_poetry_dataset()

    logger.info("Loading Arabic poetry dataset...")
    poems_df = pd.read_csv(DATASETS_DIR / 'AraPoems_Dataset.csv',
                           encoding="utf-8", dtype="string", na_filter=False)

    logger.info("Beginning the extraction of love words from the dataset.")
    love_words_df = process_poems(poems_df)

    logger.info(
        "The dataset was processed successfully. Saving the results to a CSV file.")
    love_words_csv = DATASETS_DIR / "love_words_dataset.csv"
    love_words_df.to_csv(love_words_csv, index=False)

    logger.info(
        f"Love words extracted and saved to {love_words_csv} successfully")
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
