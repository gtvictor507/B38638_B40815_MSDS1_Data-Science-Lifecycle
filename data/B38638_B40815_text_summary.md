# Text dataset summary - ../data/B38638_B40815_text.csv
Collected: 2026-12-09T07:35:46+00:00 (UTC) | Source: World Bank Documents & Reports API (https://search.worldbank.org/api/v2/wds)

## Volume
- Collected (after duplicates and short abstracts removed): 5064
- Relevance filter: 2613 removed (fewer than 2 health terms); 334 removed (off-topic document type); 271 removed (duplicate abstract)
- Final documents: 1846 (requirement: >= 300)
- Focus countries: {'BDI': 26, 'KEN': 79, 'RWA': 59, 'TZA': 64, 'UGA': 94}
- Link level: {'country': 1732, 'multi-country': 92, 'regional/global': 22}
- Rows joinable to panel on (Country Code, Year): 1623
- Panel countries with at least one document: 156 of 216

## Structure
19 columns: doc_id, country_code, country_name, year, doc_date, link_level, is_focus_country, in_panel, themes, query_theme, query_scope, doc_type, title, text, n_words, url, source, licence, relevance_hits
Words per abstract: median 190, min 30, max 562

## Data Inconsistencies
- Regional/global documents have no single ISO3 code; use them for themes, not the country-year join.
- Document date = publication date, which can lag the period it describes.
- Some abstracts are boilerplate project descriptions.
- Coverage is uneven: World Bank documents concentrate on low- and middle-income countries; many high-income countries have few or none.
- Themes are tagged by keyword from title + abstract; a document can carry several themes or none.

## Privacy, minimisation and licensing
- Only public institutional documents; no personal data about individuals.
- Minimisation: author names, keywords and full PDFs were not collected; only title + abstract + metadata.
- De-identification: emails and phone numbers in text replaced with [EMAIL]/[PHONE].
- Licence: World Bank Access to Information Policy; most documents CC BY 3.0 IGO. Cite the World Bank as source.
