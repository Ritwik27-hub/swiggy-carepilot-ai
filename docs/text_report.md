# Ticket classification report

## Cleaning

| original | cleaned |
| --- | --- |
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

Snowball stemming follows stop-word removal. For example, delivered becomes deliv, charged becomes charg, and missing becomes miss. Lemmatization would generally retain the dictionary forms deliver, charge, and missing.

## Bag of words and TF-IDF

Vocabulary size: 170. BoW shape: (900, 170), zeros: 96.09%. TF-IDF shape: (900, 170), zeros: 96.09%.

Manual example uses ticket T0545. The term refund occurs 1 times among 5 tokens and in 129 of 900 documents. TF = 1/5 = 0.2000. IDF = log(900/129) = 1.9426. Product = 0.3885.

| term | manual TF-IDF |
| --- | --- |
| come | 0.7167 |
| promis | 0.5627 |
| account | 0.5225 |
| disappoint | 0.5079 |
| refund | 0.3885 |

## Class balance

| category | count |
| --- | --- |
| refund_status | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| late_delivery | 150 |
| app_or_account | 150 |
| food_quality | 150 |

## TF-IDF logistic regression

Test macro-F1: 0.9500.

| category | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9032 | 0.9333 | 0.9180 | 30 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 1.0000 | 0.9000 | 0.9474 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |

### Confusion matrix

| actual | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 28 | 0 | 0 | 0 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

## MiniLM and PyTorch network

MiniLM produces 384-dimensional lightly cleaned, unstemmed embeddings. The network uses 128 and 64 hidden units with ReLU, dropout 0.2, Adam at 0.001 and cross-entropy on logits. Dropout helps limit overfitting.

| epoch | training loss |
| --- | --- |
| 10.0000 | 0.1388 |
| 20.0000 | 0.0554 |
| 30.0000 | 0.0245 |
| 40.0000 | 0.0252 |
| 50.0000 | 0.0100 |
| 60.0000 | 0.0080 |
| 70.0000 | 0.0051 |
| 80.0000 | 0.0048 |
| 90.0000 | 0.0035 |
| 100.0000 | 0.0031 |

Test loss in evaluation mode: 0.0656. Test macro-F1: 0.9779.

| category | precision | recall | F1 | support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9355 | 0.9667 | 0.9508 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1.0000 | 0.9667 | 0.9831 | 30 |
| payment_failure | 0.9677 | 1.0000 | 0.9836 | 30 |
| refund_status | 0.9667 | 0.9667 | 0.9667 | 30 |
| wrong_or_missing_item | 1.0000 | 1.0000 | 1.0000 | 30 |

### Confusion matrix

| actual | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 29 | 0 | 0 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 29 | 0 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

The training loss falls over the recorded epochs. Compare the held-out loss with the final training loss to assess the generalization gap.

## Classifier comparison

| category | TF-IDF F1 | MLP F1 |
| --- | --- | --- |
| app_or_account | 0.9180 | 0.9508 |
| food_quality | 0.9655 | 0.9831 |
| late_delivery | 0.9508 | 0.9831 |
| payment_failure | 0.9677 | 0.9836 |
| refund_status | 0.9474 | 0.9667 |
| wrong_or_missing_item | 0.9508 | 1.0000 |

Macro-F1 is 0.9500 for TF-IDF and 0.9779 for the MLP. The MLP is chosen for routing because it has the higher test macro-F1 on this fixed exercise split.

### Error analysis

MLP errors are listed first, followed by additional TF-IDF errors.

| ticket_id | ticket_text | category | TF_IDF | MLP | likely cause |
| --- | --- | --- | --- | --- | --- |
| T0091 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | app_or_account | The blank-screen distractor competes with the delayed-delivery wording. |
| T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | app_or_account | The app-crash distractor adds strong account-related words. |
| T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | food_quality | refund_status | Ambiguous wording or competing complaint. |
| T0756 | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | payment_failure | The wallet-payment distractor competes with the address-update request. |
| T0177 | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | wrong_or_missing_item | The delivery distractor competes with the missing-item phrase. |
| T0547 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | refund_status | The payment-failure clause shares bank and balance vocabulary with refunds. |
| T0596 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | refund_status | A wrong-item distractor follows the refund complaint. |
| T0685 | the masala dosa was spilled everywhere and the packing was leaking, also the item I paid for is missing in the delivery order #ORD001101 | food_quality | wrong_or_missing_item | food_quality | The missing-item clause distracts from the spilled-food complaint. |
| T0744 | FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART | food_quality | app_or_account | food_quality | The app-crash clause competes with the food hygiene complaint. |
| T0836 | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck | app_or_account | late_delivery | app_or_account | The delivery-partner distractor competes with the KYC complaint. |

Most errors contain a second complaint, which can introduce strong vocabulary from another category.
