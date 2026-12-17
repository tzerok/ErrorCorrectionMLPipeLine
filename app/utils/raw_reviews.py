"""
Read the raw review files into train/test-ready reviews (product_id, rating, review_text, category).

Raw files live in datasets/raw/<source>/, the source given by the folder name:
- Beer:   BeerAdvocate / RateBeer dumps, one Python-dict string per line (.json or .json.gz)
- Amazon: Amazon Reviews JSON lines (.jsonl or .jsonl.gz)

Made to be fast on millions of reviews:
1. Scan: every line is read once, in a stream, and only its rating is pulled out with a regular expression
   (no full parse), keeping (file, line number, rating) for usable lines.
2. Sample: the wanted number of reviews is picked per (file, rating) group, so the sample keeps the rating
   distribution of every file.
3. Parse: only the sampled lines are fully parsed, in parallel on all CPU cores.
"""
import ast
import gzip
import html
import json
import os
import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

from utils.string import String

REVIEW_COLUMNS = ['product_id', 'rating', 'review_text', 'category']

_BEER_RATING = re.compile(r"'review/overall': '([^']*)'")
_AMAZON_RATING = re.compile(r'"rating":\s*([0-9.]+)')
_PARSE_BATCH = 5000  # lines per parallel task


def source_of(dirpath):
    if 'Beer' in dirpath:
        return 'beer'
    if 'Amazon' in dirpath:
        return 'amazon'
    return None


def _open(path):
    if path.endswith('.gz'):
        return gzip.open(path, 'rt', encoding='utf-8')
    return open(path, 'r', encoding='utf-8')


def _scan_rating(source, line):
    """Rating (1-5) of a raw line without parsing it, or None when the line has no usable rating or text."""
    if source == 'beer':
        match = _BEER_RATING.search(line)
        if not match or "'review/text'" not in line or "'review/text': ''" in line:
            return None
        return String.scale_to_5(match.group(1))
    match = _AMAZON_RATING.search(line)
    if not match or '"text"' not in line or '"text": ""' in line:
        return None
    return String.scale_to_5(match.group(1))


def _to_review(source, line):
    """Fully parse one raw line into a review dict, or None."""
    try:
        if source == 'beer':
            record = ast.literal_eval(line)  # Python dict string, not JSON
            review = {
                'product_id': html.unescape(record.get('beer/name') or '').strip() or None,
                'rating': String.scale_to_5(record.get('review/overall')),
                'review_text': (record.get('review/text') or '').strip(),
                'category': html.unescape(record.get('beer/style') or '').strip() or None,
            }
        else:
            record = json.loads(line)
            review = {
                'product_id': record.get('asin'),
                'rating': String.scale_to_5(record.get('rating')),
                'review_text': (record.get('text') or '').strip(),
                'category': record.get('parent_asin'),
            }
    except (ValueError, SyntaxError, TypeError):
        return None
    if not review['review_text'] or review['rating'] is None:
        return None
    return review


def _parse_batch(task):
    source, lines = task
    return [review for review in (_to_review(source, line) for line in lines) if review is not None]


class RawReviews:
    def __init__(self, raw_path, workers=None):
        self.raw_path = raw_path
        self.workers = workers or os.cpu_count() or 1

    def files(self):
        """(source, path) of every raw file, in a fixed order."""
        found = []
        for dirpath, _, filenames in os.walk(self.raw_path):
            source = source_of(dirpath)
            for filename in sorted(filenames):
                if source is None:
                    print(f'Skipping {os.path.join(dirpath, filename)}: put it in a Beer or Amazon folder')
                    continue
                found.append((source, os.path.join(dirpath, filename)))
        return sorted(found, key=lambda item: item[1])

    def scan(self, files):
        """Pass 1: (file index, line number, rating) of every usable line."""
        file_ids, line_numbers, ratings = [], [], []
        for file_id, (source, path) in enumerate(files):
            print(f'Scanning {path}...')
            usable = skipped = 0
            with _open(path) as file:
                for line_number, line in enumerate(file):
                    rating = _scan_rating(source, line)
                    if rating is None:
                        skipped += line.strip() != ''
                        continue
                    file_ids.append(file_id)
                    line_numbers.append(line_number)
                    ratings.append(rating)
                    usable += 1
            print(f'  {usable:,} usable reviews, {skipped:,} skipped (no text or rating)')
        return pd.DataFrame({'file': np.array(file_ids, dtype=np.int32),
                             'line': np.array(line_numbers, dtype=np.int64),
                             'rating': np.array(ratings, dtype=np.int8)})

    @staticmethod
    def stratified_sample(index, size, seed):
        """`size` rows, spread over the (file, rating) groups in proportion to their size."""
        if size is None or size >= len(index):
            return index
        groups = index.groupby(['file', 'rating']).size()
        quota = groups / groups.sum() * size
        counts = np.floor(quota).astype(int)
        # hand out the rows lost to rounding down to the groups with the largest remainders
        remainder = (quota - counts).sort_values(ascending=False)
        counts.loc[remainder.index[:size - counts.sum()]] += 1

        parts = [index[(index['file'] == file_id) & (index['rating'] == rating)].sample(n=count, random_state=seed)
                 for (file_id, rating), count in counts.items() if count > 0]
        return pd.concat(parts)

    def parse(self, files, sampled):
        """Pass 2: fully parse the sampled lines, in parallel."""
        tasks = []
        for file_id, (source, path) in enumerate(files):
            wanted = set(sampled.loc[sampled['file'] == file_id, 'line'])
            if not wanted:
                continue
            print(f'Reading {len(wanted):,} sampled reviews from {path}...')
            batch = []
            with _open(path) as file:
                for line_number, line in enumerate(file):
                    if line_number in wanted:
                        batch.append(line)
                        if len(batch) == _PARSE_BATCH:
                            tasks.append((source, batch))
                            batch = []
            if batch:
                tasks.append((source, batch))

        print(f'Parsing on {self.workers} processes...')
        if self.workers == 1:
            results = map(_parse_batch, tasks)
            return pd.DataFrame([review for batch in results for review in batch], columns=REVIEW_COLUMNS)
        with Pool(self.workers) as pool:
            results = pool.imap(_parse_batch, tasks)
            return pd.DataFrame([review for batch in results for review in batch], columns=REVIEW_COLUMNS)

    def read(self, sample_size=None, seed=None):
        files = self.files()
        if not files:
            raise FileNotFoundError(f'No raw review files in {self.raw_path}/Beer or {self.raw_path}/Amazon')
        index = self.scan(files)
        sampled = self.stratified_sample(index, sample_size, seed)
        reviews = self.parse(files, sampled)
        return reviews.sample(frac=1, random_state=seed).reset_index(drop=True)  # mix the sources
