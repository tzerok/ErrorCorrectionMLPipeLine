# data-preparation-project

## How to run code?
### Main program
- Add dataset:
  - app/datasets/raw/Amazon/All_Beauty.jsonl.gz
  - app/datasets/raw/Beer/beeradvocate.json.gz
  - app/datasets/raw/Beer/ratebeer.json.gz

- build: `make build`
- run: `make run`

On Windows (no `make`), in PowerShell from this folder:
```powershell
docker build -t data-preparation-original .
docker run -it --rm --name data-preparation-original -v "${PWD}\app:/app" data-preparation-original
```

### Data

Dataset Used: https://cseweb.ucsd.edu/~jmcauley/datasets.html

(amazon 2023(All_Beauty),beeradvocate,ratebeer)

The pipeline reads `app/datasets/model_data/train.csv.gz` and `test.csv.gz`. When they don't exist, the first
run builds them from the raw reviews in `app/datasets/raw/` and later runs reuse them. Delete them to rebuild.

- `app/datasets/raw/Beer/`: BeerAdvocate / RateBeer dumps (`beeradvocate.json.gz`, `ratebeer.json.gz`)
- `app/datasets/raw/Amazon/`: Amazon Reviews JSON lines (`.jsonl` or `.jsonl.gz`), optional

Settings in `app/constants/const.py`:
- `RAW_SAMPLE_SIZE = 700_000`: reviews kept, stratified by file and rating (`None` keeps all)
- `RANDOM_SEED = 42`: the same sample and train/test split on every build
- `RAW_READ_WORKERS = None`: parsing processes (`None` = every CPU core)

The sample is split 75% train / 25% test, stratified by rating. Ratings are put on a 1-5 scale: RateBeer's
`x/20` as a fraction (1 + round(x/20 * 4)), BeerAdvocate's 0-5 and Amazon's 1-5 rounded to whole stars.


### Model
- Trained & Evaluated on Google Colab with GPU
- Link to datasets:
https://drive.google.com/file/d/1QeRxG70lheckH1-XzC8EhJ4ueZgINkIk/view?usp=sharing


## Code structure
- **constants**: contains constants, enum, etc.
- **datasets**: folder to store raw data and processed data
- **model**: classification model
- **tasks**: contains all tasks
- **utils**: contains reusable codes (e.g. read_file, string_processing, raw_reviews)
