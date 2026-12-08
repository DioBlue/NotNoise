# Results guide

The [summary tables](tables/) and [logs](logs/) use the same four experiment groups. Scores are three-class Macro-F1 or accuracy in percent. Differences are percentage points, calculated before rounding. Each retained query has equal weight unless a table specifies frame or film weighting. Invalid and missing predictions stay in the denominator. Model means weight each model equally.

## Sentiment evidence in social media

The six readers were evaluated on 1,037 Twitter-2015 and 1,234 Twitter-2017 test queries. M-Q supplies the target, M-I adds the image to the target, M-T supplies the tweet and target, and M-R1 supplies all three. Filter by dataset, model, and condition to recover one evaluation. The expert annotation rates are published aggregates from 200 cases per dataset. The file includes the source citation. [Comparisons and examples](tables/social_media/) · [Per-query predictions](logs/social_media/twitter_predictions.csv)

## Frames, descriptions, and holders

The main comparison pairs the frame (P-R1), a shared description D_A (P-R4), and both (P-R6) on the same 227 queries. P-H removes the holder from the frame query. The DeepSeek high configuration accepts a single Markdown fence around a valid JSON answer. The off and high configurations also differ in prompting, decoding constraints, and token budget. The original eight-condition evaluation preserves the initial parser and caption-length decisions. [Input scores](tables/film_inputs/film_inputs.csv) · [Holder effects](tables/film_inputs/holder_and_reasoning.csv) · [Model settings](tables/film_inputs/model_settings.csv) · [Scored records](logs/film_inputs/film_inputs_and_holders.csv)

D_V is written by each reader. Its comparison uses P-R1, P-R3, and P-R5. Overlength descriptions were retained verbatim for eight configurations. The GPT-6 Astra row uses the original length rule. D_S is written by one independent generator and shared by six readers. Its comparison uses the matched full-frame baseline from the region experiments. Within each bank, “add frame” means joint minus description and “add description” means joint minus frame. [Description sources](tables/film_inputs/description_banks.csv) · [D_S paired intervals](tables/film_inputs/shared_description_intervals.csv) · [Matched predictions](logs/film_inputs/description_banks.csv)

To trace one result, filter the matched predictions to bank D_S, model qwen3vl, and condition DS. The 227 rows contain 116 correct predictions and yield 34.93 Macro-F1. Filter the same bank and reader to V_full_DS for the joint input. The difference from DS is +10.24 points. Join a film query to the holder, target, and image hash using query_id in the log and id in [queries.jsonl](../metadata/queries.jsonl).

The transfer evaluation applies encoders trained on Twitter-2015 or Twitter-2017 to the film queries. The per-seed results preserve the training dataset and checkpoint identity. The seed summary gives the mean and sample standard deviation across 13, 42, and 87. T and V denote text and image routes, J denotes a joint route, and Q denotes a query route. D_A and D_V suffixes identify the text source. [Per-seed scores](tables/film_inputs/encoder_transfer.csv) · [Seed summaries](tables/film_inputs/encoder_seed_summary.csv) · [Transfer predictions](logs/film_inputs/encoder_transfer.csv)

## Visual grounding and mask placement

Each row of the region log holds the predictions for one reader and query. V_full is the intact region-run frame. V_sham keeps only the holder and target, V_key hides their union, and V_equal_area hides an equally large region at a reviewed placement. The first_draw column preserves the initial placement result. Fields ending in _DA keep the full-frame description fixed. The intact-frame baseline comes from the same region run as its masks. The full-frame input comparison above has its own baseline.

The six local readers share all 227 queries, the 70 zero-overlap queries, and the 27 reviewed background-only queries. The additional DeepSeek comparison covers the intact, pair-only, and pair-masked views. In the transition counts, a correction or a new error is measured from the intact frame to the pair-only view. The neutral counts compare intact and pair-masked views. [Placement scores](tables/visual_grounding/mask_placement.csv) · [Label transitions](tables/visual_grounding/region_transitions.csv) · [Matched predictions](logs/visual_grounding/region_predictions.csv)

## Robustness and annotation

C1 is the adjudicated reference. A and B are independent annotations of all 227 queries. AB uses their common label on 132 queries. C1_on_AB uses C1 on those same queries. ABC retains the 94 queries with three-way agreement. A0_214, H1_raw_214, and C1_214 follow successive reference labels on the same 214 queries. The selection log links original candidate IDs to retained or replacement queries. [Scoring references](tables/robustness/scoring_references.csv) · [Agreement coefficients](tables/robustness/label_agreement.csv) · [Individual votes](logs/robustness/annotation_votes.csv)

The film bootstrap draws 13 films with replacement 10,000 times. Each draw keeps a film’s queries together and is shared by the paired conditions and models. The limits are the 2.5th and 97.5th percentiles. The reference-sensitivity analysis uses seed 20261030. The D_S and equal-area comparisons use seed 42. The deletion log identifies each omitted film. Query, frame, and film weighting give the chosen unit equal total weight before the confusion matrix is scored. [Film intervals](tables/robustness/film_sensitivity.csv) · [Leave-one-film-out estimates](logs/robustness/film_deletions.csv) · [Weighting](tables/robustness/weighting.csv)

In the sensitivity tables, gain_difference is the gain from adding the frame minus the gain from adding D_A. Surround denotes the view with the holder and target masked. loss_with_description is intact minus surround with D_A held fixed. reduction_in_loss is the masking loss without D_A minus the loss with D_A. frame_minus_own uses P-R1 and P-R3 from the scored film-input log. That log preserves the original P-R3 caption-length decisions for the hosted readers. The separate D_V comparison identifies its length rule explicitly.

An empty hash field indicates that the source log did not record that hash. The [checksums](SHA256SUMS.txt) cover every result CSV.

