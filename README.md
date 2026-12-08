# Multimodal Sentiment Exploration

This project explores how models use images and text to judge a person's attitude toward a specific target. The current film dataset pairs 211 frames from 13 silent films with 227 bilingual queries identifying who holds the attitude and what it is directed toward.

The experiments compare predictions from the frame, a description of the scene, or both. Region masks let you test how predictions change when the holder and target are masked together, when only those regions remain visible, or when an equally large region is masked elsewhere. A separate pipeline supports target-oriented sentiment experiments on Twitter-2015 and Twitter-2017.

## Current results

| Experiment | What the results show | Summary tables | Prediction and annotation logs |
|---|---|---|---|
| Sentiment evidence in social media | Across six models, adding the image to a target and its tweet changed mean Macro-F1 by −1.09 points on Twitter-2015 and +1.12 on Twitter-2017. | [Twitter input comparisons](results/tables/social_media/twitter_inputs.csv) | [Twitter predictions](results/logs/social_media/) |
| Frames, descriptions, and holders | On 227 film queries, nine models averaged 59.80 Macro-F1 from the frame, 55.76 from the shared description, and 63.38 from both. Other comparisons vary the description writer, omit the holder, or transfer encoders trained on tweets. | [Film input comparisons](results/tables/film_inputs/film_inputs.csv) · [All film comparisons](results/tables/film_inputs/) | [Film prediction logs](results/logs/film_inputs/) |
| Visual grounding and mask placement | Moving a mask of the same area away from the holder and target raised six-model mean Macro-F1 by 12.64 points overall and 11.98 on the 70 zero-overlap queries. | [Mask placement](results/tables/visual_grounding/mask_placement.csv) · [Fixed descriptions and masks](results/tables/visual_grounding/masking_with_descriptions.csv) | [Predictions and mask reviews](results/logs/visual_grounding/) |
| Robustness and annotation | Adding the frame to the shared description raised mean Macro-F1 by 7.62 points. The film-bootstrap 95% interval was 4.29 to 11.18. The tables also show how the estimate changes with the reference annotator and scoring weight. | [Film sensitivity](results/tables/robustness/film_sensitivity.csv) · [Scoring references](results/tables/robustness/scoring_references.csv) | [Film deletions and annotation records](results/logs/robustness/) |

The [results guide](results/README.md) explains the input conditions, matched baselines, scoring units, and how to trace a score to individual predictions.

## Try the scorer

From the repository root, score a saved Qwen3-VL-4B-Instruct run on the shared descriptions. This command uses Python 3.11 and the files in the repository.

```sh
python score.py metadata/examples/qwen3vl_ds.jsonl
```

The reference run has 116 correct predictions across 227 queries, with 51.10% accuracy and 34.93% Macro-F1. The scorer prints both metrics on a 0–1 scale.

## Reconstruct the film dataset

Download the exact file for each film below and save it under its listed name in `datasets/videos/`. The 13 files total 3.31 GB. The download links identify the editions used to create the dataset.

| ID | Film and source item | Video file |
|---|---|---|
| film_01 | [Broken Blossoms](https://archive.org/details/Broken.Blossoms) | [Broken_Blossoms.mp4](https://archive.org/download/Broken.Blossoms/Broken_Blossoms.mp4) |
| film_02 | [Behind the Screen](https://archive.org/details/CC_1916_11_13_BehindtheScreen) | [CC_1916_11_13_BehindtheScreen.mpg](https://archive.org/download/CC_1916_11_13_BehindtheScreen/CC_1916_11_13_BehindtheScreen.mpg) |
| film_03 | [One A.M.](https://archive.org/details/CC_1916_08_07_One_A_M) | [CC_1916_08_07_One_A_M.mpg](https://archive.org/download/CC_1916_08_07_One_A_M/CC_1916_08_07_One_A_M.mpg) |
| film_04 | [The Count](https://archive.org/details/CC_1916_09_04_TheCount) | [CC_1916_09_04_TheCount.mpg](https://archive.org/download/CC_1916_09_04_TheCount/CC_1916_09_04_TheCount.mpg) |
| film_05 | [The Adventurer](https://archive.org/details/CC_1917_10_22_TheAdventurer) | [CC_1917_10_22_TheAdventurer.mpg](https://archive.org/download/CC_1917_10_22_TheAdventurer/CC_1917_10_22_TheAdventurer.mpg) |
| film_06 | [The Cure](https://archive.org/details/CC_1917_04_16_TheCure) | [CC_1917_04_16_TheCure.mpeg](https://archive.org/download/CC_1917_04_16_TheCure/CC_1917_04_16_TheCure.mpeg) |
| film_07 | [The Fireman](https://archive.org/details/CC_1916_06_12_TheFireman) | [CC_1916_06_12_TheFireman.mpg](https://archive.org/download/CC_1916_06_12_TheFireman/CC_1916_06_12_TheFireman.mpg) |
| film_08 | [The Floorwalker](https://archive.org/details/CC_1916_05_15_TheFloorwalker) | [CC_1916_05_15_TheFloorwalker.mpg](https://archive.org/download/CC_1916_05_15_TheFloorwalker/CC_1916_05_15_TheFloorwalker.mpg) |
| film_09 | [The Immigrant](https://archive.org/details/CC_1917_06_17_TheImmigrant) | [CC_1917_06_17_TheImmigrant.mpg](https://archive.org/download/CC_1917_06_17_TheImmigrant/CC_1917_06_17_TheImmigrant.mpg) |
| film_10 | [The Pawnshop](https://archive.org/details/CC_1916_10_02_ThePawnshop) | [CC_1916_10_02_ThePawnshop.mpg](https://archive.org/download/CC_1916_10_02_ThePawnshop/CC_1916_10_02_ThePawnshop.mpg) |
| film_11 | [The Rink](https://archive.org/details/CC_1916_12_04_TheRink) | [CC_1916_12_04_TheRink.mpg](https://archive.org/download/CC_1916_12_04_TheRink/CC_1916_12_04_TheRink.mpg) |
| film_12 | [The Vagabond](https://archive.org/details/CC_1916_07_10_TheVagabond) | [CC_1916_07_10_TheVagabond.mpg](https://archive.org/download/CC_1916_07_10_TheVagabond/CC_1916_07_10_TheVagabond.mpg) |
| film_13 | [Seven Years Bad Luck](https://archive.org/details/silent-seven-years-bad-luck) | [Seven Years Bad Luck.avi](https://archive.org/download/silent-seven-years-bad-luck/Seven%20Years%20Bad%20Luck.avi) |

Install Pillow and put FFmpeg on your PATH. Then run:

```sh
python -m pip install Pillow==11.3.0
python extract_frames.py
python build_regions.py
```

`metadata/films.json` gives the filename, byte length, and SHA-256 of each video. `metadata/frames.jsonl` identifies each of the 211 frames by film ID, presentation timestamp (PTS), time base, timestamp in seconds, and output filename. The extractor applies the recorded seek and timestamp settings and selects the first video stream at the exact PTS. It writes each shared frame once under `datasets/frames/`. Multiple queries can point to the same frame.

The extractor checks the source video SHA-256, dimensions and decoded RGB SHA-256, and reports the number of matching PNG file hashes. Add `--strict-png` for byte-for-byte verification. The reference files were generated with FFmpeg 9.0.2 (Gyan essentials build). For a single film or a different download directory, use `python extract_frames.py --film film_01 --videos /path/to/videos`.

`build_regions.py` combines the frames with the published masks and verifies 908 rendered PNGs against their recorded hashes. The output layout is `datasets/regions/<query_id>/<condition>.png`.

## Queries, labels, and descriptions

| Path under `metadata/` | Contents |
|---|---|
| `queries.jsonl` | 227 holder–aspect queries in Chinese and English. Join to frames and descriptions on `image_sha256` and to labels and masks by query ID. |
| `labels/C1_all227.jsonl` | Final three-way labels for all 227 queries. The classes are negative (64), neutral (113), and positive (50). |
| `labels/H1_completed_all227.jsonl`, `labels/strict214/` | Completed human labels, plus the 214-query pool with original assistant, human, and adjudicated labels on the same examples. |
| `captions/D_A.jsonl` | One assistant-written description per frame. `raw_output` is the final text. The first draft is also included. |
| `captions/D_V/*.jsonl` | One bank per model configuration. Each of the ten configurations supplies its own description for every frame. |
| `captions/D_S.jsonl` | 211 shared descriptions generated with DeepSeek Flash using a prompt focused on visible actions and spatial relationships. Each reader receives the same text. |
| `captions/index.json`, `caption_prompts.json` | Generator IDs, bank sizes, source file hashes, and caption instructions indexed by SHA-256. |
| `regions.jsonl`, `masks/` | Reviewed holder and aspect masks, matched-area control masks, overlap counts, and background-only subset membership. |

The file `SHA256SUMS.txt` lists the SHA-256 of each metadata file and mask.

Each caption retains its original wording, generator, prompt hash and text hash. `status` records usability under the uncapped scoring protocol and `original_status` preserves the original decision. A query selects a holder and an aspect within one frame. All 227 queries form the main film evaluation pool.

## Run a film experiment

`experiment.py prepare` writes the exact message sequence for inspection, with repo-relative image paths. `run` sends those inputs to an OpenAI-compatible chat-completions endpoint. Set `VLM_API_KEY` if the server requires authentication. Pass the model ID advertised by your server.

```sh
python experiment.py prepare P-R3 --dv qwen3vl --output runs/dv_requests.jsonl
python experiment.py run V_full_DS --base-url http://127.0.0.1:8080/v1 --model YOUR_MODEL_ID --output runs/joint.jsonl
python score.py runs/joint.jsonl
```

| Condition | Input |
|---|---|
| `P-Q` / `P-H` | Holder and aspect alone / original frame and aspect with the holder field removed. |
| `P-R1` / `P-R2` | Original frame and query / image-description dialogue followed by the query. |
| `P-R3` / `P-R4` | Model’s own D_V / assistant D_A, followed by the query. |
| `P-R5` / `P-R6` | Original frame with D_V / D_A, followed by the query. |
| `V_full` / `V_key` / `V_sham` | Full frame / holder–aspect union masked / all pixels outside that union masked. |
| `V_equal_area` | A control mask covers the same number of pixels as the holder–aspect union. |
| `DA`, `DV`, `DS` | Description and query. Append a bank name to a visual condition, as in `V_key_DV` or `V_full_DS`, to combine them. |

For input-order comparisons, use `V_full_DV_repeat` and `V_full_DV_text_first`, or the corresponding D_A conditions.

For D_V conditions, select a generator with `--dv`. The ten keys are `qwen3vl`, `qwen35`, `internvl`, `gemma4`, `qwen38`, `minicpm47`, `deepseek-none`, `deepseek-high`, `gpt6`, and `kimi`. Original-prompt runs use the default. For a direct-answer run on a server that supports JSON Schema, `--strict-json` applies the v2 classification instruction and schema. Server-side model loading, image preprocessing, and thinking settings belong to the selected deployment.

For native Qwen3-VL inference, install the model environment described below and point the reader at a local checkpoint:

```sh
python experiment.py run-hf P-R1 --model models/Qwen-VL-4B-Instruct --device cuda --output runs/qwen_image.jsonl
```

## Evaluate predictions

The scorer expects one JSON record per query with `id`, `prediction` (a class name or `null`), and optionally `status`. Invalid outputs count as failures. The fourth confusion-matrix column contains failures. Each file represents one model and condition.

```sh
python score.py runs/joint.jsonl --track C1 --weight film
python score.py runs/joint.jsonl --subset background_only
```

Choose `query`, `image`, or `film` to give equal total weight to each unit before computing the confusion matrix and Macro-F1. The equal-area control has 70 queries with zero overlap with the annotated union. Of those, 27 also meet the reviewed background-only criterion. The published masks reproduce the reviewed choices. To explore other placements, run `python search_regions.py QUERY_ID --output candidate.png` with NumPy and SciPy installed.

For a paired Macro-F1 difference, compare two prediction files in the order first minus second. The command resamples 13 films together with their queries (10,000 draws, seed 42) and reports the 95% percentile interval and each leave-one-film-out estimate.

```sh
python compare_films.py metadata/examples/qwen3vl_full_ds.jsonl metadata/examples/qwen3vl_ds.jsonl
```

## Twitter experiments and local models

The Twitter pipeline covers Twitter-2015 and Twitter-2017. Download the [TomBERT data](https://github.com/jefferyYu/TomBERT) and place its `twitter2015/`, `twitter2017/`, `twitter2015_images/`, and `twitter2017_images/` folders directly under `datasets/MASC/MASC_Twitter_images/`.

Use Python 3.11 with PyTorch and torchvision built for your hardware. Install the pinned experiment dependencies and the local package:

```sh
python -m pip install -r requirements-runtime.txt
python -m pip install -e .
python -m mmasc.prepare --config configs/round1.json
python -m mmasc.clip_roberta_matrix plan
```

`configs/round1.json` lists the local snapshots for RoBERTa-base, CLIP ViT-B/32, and Qwen3-VL-4B-Instruct. Place them at those paths before inventorying the weights. The following example trains a text probe on Twitter-2015, selects on development data, and scores the test split. Run the shell commands in Bash.

```sh
python -m mmasc.preflight --inventory
bash scripts/round1.sh probe-train twitter2015 text 42
bash scripts/round1.sh probe-predict twitter2015 text 42 test
```

Use `target`, `text`, or `image` to select the probe input. `configs/` also contains the CLIP–RoBERTa fusion and fine-tuning settings. The corresponding model, training, and evaluation modules live in `src/mmasc/`.

Run `python -m pytest -q` for the implementation tests. Optional upstream parity tests use the [RCML](https://github.com/jiajunsi/RCML) and [MISA](https://github.com/declare-lab/MISA) checkouts under `references/jiajunsi__RCML/` and `references/declare-lab__MISA/`, at revisions `c9c5ab41e6fe62a85e5f6441a4dc7b568e1fa421` and `ec42faddde0d210cf7368aebf2118fe9570e7102`, respectively.

## License

Project code is available under the [MIT License](LICENSE). Original annotations, result tables, and the compilation of prediction records are available under [CC BY 4.0](metadata/LICENSE.md). The [MISA notice](src/mmasc/MISA_LICENSE.txt) accompanies the upstream implementation contributions.

We will continue to update the datasets, experiments, and analysis tools as this exploration develops.

