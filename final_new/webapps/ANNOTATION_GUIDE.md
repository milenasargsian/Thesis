# Labelling a page's elements by hand (for checking the LLM)

You get two files: the page (`index.html`, open it in a browser) and a table
(`labels_human_TEMPLATE.csv`, open it in Excel). Every row of the table is one element of the
page: its text and its HTML tag.

**Fill the `role` column with exactly one of the words below.** Work alone: do not look at the
LLM's labels (`labels_llm.csv`) or at another person's labels.

**Easiest:** use `labels_human_TEMPLATE.xlsx` instead of the CSV: it has a drop-down list of the
roles in column D and the instructions inside. Save it as .xlsx and send it back; step 5 reads it
directly (`labels_human1.xlsx`, `labels_human2.xlsx`).

With the CSV in Excel: fill only the `role` column (column D). Do not sort, add or delete rows. Save with
**File → Save As → "CSV UTF-8 (Comma delimited) (*.csv)"**, named `labels_human1.csv` (first person)
or `labels_human2.csv` (second person). If Excel asks about keeping the format, choose to keep it.
Google Sheets works too: File → Download → Comma-separated values (.csv).

| role | Use it for |
|---|---|
| heading | page title, section titles, product names used as titles |
| navigation | logo, menus, navigation links, breadcrumbs, search box, cart, footer links |
| body_text | sentences and paragraphs that describe or explain |
| image_media | pictures, illustrations, icons, video |
| price | prices, old prices, monthly payments, fees |
| spec_data | specifications and feature values (e.g. 16 GB, 1.6 kg), comparison table cells and headers |
| rating_review | star ratings, scores, review texts, testimonials |
| button_cta | buttons and calls to action |
| form_input | text fields, checkboxes, drop-down lists |
| ad_promo | advertising, sponsored content, promotional banners, badges such as "Sale" or "Best seller", discount codes |
| fine_print | small print, legal notes, disclaimers, footnotes, conditions |
| other | anything that fits none of the above |

Notes:
- Label what the element **is on the page**, not what it is about: "Best seller" on a product card
  is a badge (ad_promo), even though it says something about sales.
- Some rows are small parts of a bigger element (for example the stars inside a rating, or the
  currency "AMD" next to a price). Label the part itself.
- The FAQ questions open when clicked; click them in the browser to see the answers, which are
  also rows in the table.
- If two roles seem to fit, pick the one a typical visitor would notice it as. Do not leave
  rows empty; use `other` if nothing fits.

This takes about 20–30 minutes for the laptop page (144 elements).
