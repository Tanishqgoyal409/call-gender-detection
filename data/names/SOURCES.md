# Name datasets

`name_gender_sources.csv.gz` combines four public sources of first-name gender data. It is built by
`scripts/build_names.py` and read by `gender_detection/names.py`. It has 104,596 names.

| Column | Source | Licence |
|---|---|---|
| `rolls_f`, `rolls_m` | Indian electoral rolls, first names by state and birth year, 31 states. Sood, G. (2018), *Parsed Indian Electoral Rolls*, Harvard Dataverse, [doi:10.7910/DVN/WZGJBM](https://doi.org/10.7910/DVN/WZGJBM), file `in_rolls_state_year_fn_naampy_x1k.csv.gz` | CC0 1.0 |
| `wgnd_in_f`, `wgnd_in_m`, `wgnd_world_m_share`, `wgnd_world_countries` | World Gender Name Dictionary 2.0, WIPO. Raffo, J. (2021), Harvard Dataverse, [doi:10.7910/DVN/MSEGSJ](https://doi.org/10.7910/DVN/MSEGSJ), file `wgnd_2_0_name-gender-code.tab`. India kept separately; the other countries averaged | CC0 1.0 |
| `uci_f`, `uci_m` | "Gender by Name", UCI Machine Learning Repository dataset 591 (2020): US Social Security records 1880–2019, England and Wales, British Columbia and Australian baby names. [doi:10.24432/C55G7X](https://doi.org/10.24432/C55G7X) | CC BY 4.0 |

A name is kept when one source with real support knows it: at least 1,000 roll records, at least 100 UCI records,
or WGND entries in at least 3 countries outside India.

## How a name gets a gender

The rule is in `lookup()` in `gender_detection/names.py`. A name gets a gender only when:

1. every source that knows the name points the same way, and
2. no source calls it shared, meaning a majority below 75%, and
3. at least one source is 98% sure.

So Kiran stays unknown, because it is shared in the US data and in WGND India. Zayan, which is missing from the
Indian rolls, is male: 100% of 1,004 US/UK/Canada/Australia records and all 9 WGND countries.
