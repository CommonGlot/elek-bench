# elek-bench

A multilingual benchmark for main-content extraction from web pages.

- Data: [CommonGlot/elek-bench](https://huggingface.co/datasets/CommonGlot/elek-bench) on Hugging Face.
- 6,798 Common Crawl pages in 305 language labels and 34 scripts, plus pages that are mostly code, URLs, HTML,
  math or data (GlotLID `zxx_*` labels).
- Main content chosen by Claude (claude-opus-5-6) block by block. Not reviewed by people.
- Splits: train 4,800, dev 1,383, test 615 pages. One page per host; a host is in one split only.
- Each page also has a usefulness score (0-3) of elek's extracted text, by Claude (claude-opus-5-5).

## Results

Word F1 on the test split (611 pages with main content). Top 30 languages: the 30 largest Common Crawl languages.

| | all | top 30 languages | other languages | zxx (code, data) |
|---|---|---|---|---|
| elek | 0.837 | 0.813 | 0.892 | 0.821 |
| rs-trafilatura | 0.769 | 0.751 | 0.834 | 0.711 |
| Trafilatura (`include_comments=False`) | 0.741 | 0.733 | 0.794 | 0.673 |
| Atlantic-CC extractor | 0.736 | 0.716 | 0.794 | 0.704 |
| Resiliparse | 0.725 | 0.709 | 0.790 | 0.666 |

- elek's second block model is trained on the train and dev splits.

## Use

```
pip install pyarrow
python evaluate.py --extractor elek                     # test split, downloaded from Hugging Face
python evaluate.py --pred my_outputs/ --split dev,test  # one <file_id>.txt per page
```

- Tokens are Unicode words. Scripts written without spaces count one token per character.
- Results for all pages, top 30 languages, other languages, `zxx` pages, each script and each language.

## Scripts

- `evaluate.py`: scores an extractor or a folder of outputs.
- `pages.py`: indexes WARC files (GlotLID v4 labels) and picks pages for language diversity: the 30 largest
  Common Crawl languages, every script, small languages, every zxx label with different second languages.
- `label.py`: labels the main-content blocks and the usefulness of each page with Claude, and exports the parquet files.

## How the pages were chosen

- dev and test: 2,000 pages of 12 WARC files of CC-MAIN-2026-51. train: 4,800 pages of 16 other WARC files.
- Page language: GlotLID v4 on the text of elek and Resiliparse.
- Spread over page types and domains.

## How the labels were made

- Claude got the page title and the numbered text blocks (elek's segmentation) and picked the main-content blocks.
- The same rules for every language and script (see `label.py`).

## Limits

- Labels come from one model. Some pages are hard to decide (listings, product pages).
- Blocks follow elek's segmentation.
- Groups with few pages vary a lot.

## License

- Code: Apache-2.0. Labels: CC-BY-4.0. HTML pages: from Common Crawl, under its terms of use.

## Contributing

- Issues and pull requests are welcome.
