# Policy retrieval report

## Chunking

Section chunks: 12. Fixed-size 200-character chunks: 15.

The following fixed chunks start and end inside words. This splits meaning across chunks and can weaken retrieval.

| chunk | start excerpt | end excerpt |
| --- | --- | --- |
| F003 | 'ent method. Wallet refunds are inst' | 'approved, not when the order was pl' |
| F006 | 'und of up to 100 percent of the aff' | ' the order is not confirmed, the am' |
| F010 | 'ked up it cannot be cancelled.\n\n## ' | 'd at checkout. Discounts are not co' |

## Cosine verification

Compared 66 section-vector pairs with scikit-learn. Largest absolute difference: 3.886e-16.

## Retrieval evaluation

Fixed chunks count as hits when they overlap the correct section. The keyword baseline counts distinct non-stopword query terms in each section. Ties use chunk ID.

| method | hit@1 | hit@3 |
| --- | --- | --- |
| section | 10/12 (83.3%) | 11/12 (91.7%) |
| fixed | 10/12 (83.3%) | 11/12 (91.7%) |
| keyword | 5/12 (41.7%) | 8/12 (66.7%) |

| question | correct | section top 1 | fixed top 1 | keyword top 1 | top score |
| --- | --- | --- | --- | --- | --- |
| My food reached after an hour, do I get anything for the wait? | P01 | P04 | F005 | P04 | 0.4460 |
| How long until the money is back in my bank account after cancelling? | P02 | P02 | F003 | P05 | 0.5340 |
| They forgot to include my raita | P03 | P03 | F004 | P01 | 0.3080 |
| The biryani was stone cold and soggy when it arrived | P04 | P04 | F005 | P04 | 0.2763 |
| Amount debited from my UPI but the order did not go through | P05 | P05 | F006 | P02 | 0.5190 |
| Can I pay by cash for a 3000 rupee order? | P06 | P06 | F008 | P01 | 0.5507 |
| I changed my mind right after placing the order, any charge? | P07 | P07 | F009 | P07 | 0.4088 |
| Can I use two coupons together? | P08 | P08 | F010 | P01 | 0.4246 |
| I got a new SIM and need to update my registered number | P09 | P09 | F011 | P09 | 0.4905 |
| The app freezes whenever I open the cart | P10 | P10 | F013 | P10 | 0.5306 |
| Do Gold members pay delivery fee on small orders? | P11 | P11 | F008 | P11 | 0.6623 |
| Nobody solved my issue for three days, who do I talk to? | P12 | P03 | F015 | P02 | 0.3322 |

### Keyword failures recovered by semantic retrieval

| question | correct | keyword top 1 | likely vocabulary gap |
| --- | --- | --- | --- |
| How long until the money is back in my bank account after cancelling? | P02 | P05 | Bank-account wording differs from refund approval and payment-method wording. |
| They forgot to include my raita | P03 | P01 | Raita and forgot do not appear in the missing-item policy. |
| Amount debited from my UPI but the order did not go through | P05 | P02 | Debited and did not go through express a failed payment indirectly. |
| Can I pay by cash for a 3000 rupee order? | P06 | P01 | Pay by cash differs from the Cash on Delivery heading. |
| Can I use two coupons together? | P08 | P01 | Coupons is a synonym for promo codes. |

### Semantic top-one failures

| question | correct | section top 1 | likely reason |
| --- | --- | --- | --- |
| My food reached after an hour, do I get anything for the wait? | P01 | P04 | Food and arrival resemble food-quality wording, while compensation is implicit. |
| Nobody solved my issue for three days, who do I talk to? | P12 | P03 | The general unresolved issue wording lacks the policy's explicit escalation terms. |

## Refusal threshold

MIN_SCORE = 0.20. The lowest in-scope top score is 0.2763; the highest out-of-scope score is 0.1381. The threshold separates these examples. It was chosen on this small evaluation set and needs independent validation.

| question | top policy | top score | answer |
| --- | --- | --- | --- |
| What is the capital of Australia? | P11 | 0.0207 | No policy found for this question. |
| Recommend a good laptop under 60000 rupees | P10 | 0.1381 | No policy found for this question. |
| How do I invest in mutual funds? | P02 | 0.0462 | No policy found for this question. |

Out-of-scope refusals: 3/3. In-scope questions wrongly refused: 0/12. Correct policy citations: 10/12.

## Retrieval and fine-tuning

Policy thresholds and timelines can change frequently.
Retrieval uses the current handbook when answering.
A policy update requires rebuilding the affected index.
The retrieved passage provides a source for review.
Retraining after every policy change would cost time and require new evaluation.
Retrieval can still select an incorrect passage, so its results need monitoring.
Refund-risk prediction benefits from a trained model because it learns patterns from labelled orders.
A handbook search alone cannot estimate a probability for a new order.
