# elek-bench

A multilingual benchmark for main-content extraction from web pages.

- Pages from Common Crawl (CC-MAIN-2026-51) in about 250 languages and scripts, plus pages that are mostly
  code, URLs, HTML or data (GlotLID `zxx_*` labels).
- Same format as [WCXB](https://huggingface.co/datasets/murrough-foley/web-content-extraction-benchmark):
  `main_content`, `with` snippets (must be extracted), `without` snippets (must not be).
- Labels are silver: made automatically, not reviewed by people.
- Status: in development.
- Data: [CommonGlot/elek-bench on Hugging Face](https://huggingface.co/datasets/CommonGlot/elek-bench): 6,798 pages
  (train 4,800, dev 1,383, test 615) with main content chosen by Claude, HTML included (`hf_export.py`).

## How the pages were chosen

- Every HTML page of 12 WARC files, from 12 crawl segments.
- Page language: GlotLID v4 on the text of two extractors.
- One page per host. Hosts used to train the elek block model are left out.
- At most 150 pages per language label.
- Split by host: 30% test, 70% dev.

## How the labels were made

- Units: the text blocks of the page (elek's segmentation).
- Boilerplate: a block whose text is also on at least 2 other pages of the same host (from the same crawl).
  Other pages that share most of the page's text (print or query variants) are not used.
- Content: any other block kept by at least 3 of 5 extractors: Resiliparse, Trafilatura, rs-trafilatura,
  the Atlantic-CC extractor and elek (rules only, `model=False`).
- `with`: snippets of blocks most extractors keep. `without`: snippets of boilerplate blocks.

## Limits

- Silver labels follow what most extractors agree on. Text that all of them miss, or all of them keep wrongly,
  is not corrected.
- elek is one of the five extractors and its segmentation defines the blocks.

## Use

```
python evaluate.py data --split test --extractor elek
python evaluate.py data --split test --pred my_outputs/      # one <file_id>.txt per page
```

- Word F1 against `main_content`. Scripts written without spaces count one token per character.
- Results for all pages, top 30 languages, other languages, `zxx` pages, each script and each language.

## License

- Code: Apache-2.0. Labels: CC-BY-4.0. HTML pages: from Common Crawl, under its terms of use.

## Contributing

- Issues and pull requests are welcome.
