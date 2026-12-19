# Care agent report

## Routing rules

| condition | action |
| --- | --- |
| Empty message or malformed ID | Refuse without tools |
| Well-formed ID | Verify with get_order_details and stop if missing |
| Verified ID or remembered lateness follow-up | Call check_delay_compensation |
| Explicit refund-risk question with verified ID | Call predict_refund_risk |
| Policy question | Call search_policy |
| Earlier-message question | Recall similar user turns |
| Name, city or order reminder | Read saved key facts |

Validate empty messages and malformed IDs before calling tools. Verify a well-formed order ID with get_order_details. Stop if it is not found.

For verified orders, call check_delay_compensation. Reuse the last verified ID for lateness or compensation follow-ups. Call predict_refund_risk when the customer asks about refund risk.

Use search_policy for policy questions. For questions about earlier messages, use vector recall. For name, city or order reminders, use the saved key facts.

The ticket classifier supplies a category during perception. Explicit routing rules take priority for order validation and memory.

## Scripted session

### Turn 1

User: Hi, I am Aarav from Pune.

Answer: Hello, Aarav. How can I help? [MEMORY]

Tools called: none. Buffer view: 0 tokens. Older messages dropped: False.

Recalled turns: none.

### Turn 2

User: My order ORD000266 was very late.

Answer: Order ORD000266 was 104 minutes late. The compensation is INR 100. [P01]

Tools called: get_order_details, check_delay_compensation. Buffer view: 13 tokens. Older messages dropped: False.

Recalled turns: none.

### Turn 3

User: Will I get any compensation for it?

Answer: Order ORD000266 was 104 minutes late. The compensation is INR 100. [P01]

Tools called: get_order_details, check_delay_compensation. Buffer view: 31 tokens. Older messages dropped: False.

Recalled turns: none.

### Turn 4

User: Also what is the refund timeline for UPI?

Answer: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

Tools called: search_policy. Buffer view: 50 tokens. Older messages dropped: False.

Recalled turns: none.

### Turn 5

User: Can I use two promo codes next time?

Answer: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]

Tools called: search_policy. Buffer view: 103 tokens. Older messages dropped: False.

Recalled turns: none.

### Turn 6

User: How do I change my registered mobile number?

Answer: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]

Tools called: search_policy. Buffer view: 138 tokens. Older messages dropped: False.

Recalled turns: none.

### Turn 7

User: Do Gold members get free delivery?

Answer: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]

Tools called: search_policy. Buffer view: 149 tokens. Older messages dropped: True.

Recalled turns: none.

### Turn 8

User: The app freezes on the cart page.

Answer: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]

Tools called: search_policy. Buffer view: 115 tokens. Older messages dropped: True.

Recalled turns: none.

### Turn 9

User: What is the cancellation fee after the restaurant accepts?

Answer: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]

Tools called: search_policy. Buffer view: 148 tokens. Older messages dropped: True.

Recalled turns: none.

### Turn 10

User: Is Cash on Delivery allowed for a 2500 rupee order?

Answer: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]

Tools called: search_policy. Buffer view: 131 tokens. Older messages dropped: True.

Recalled turns: none.

### Turn 11

User: Remind me which order I complained about and what is my name?

Answer: Your order was ORD000266. Your name is Aarav. [MEMORY]

Tools called: none. Buffer view: 134 tokens. Older messages dropped: True.

Recalled turns: none.

### Turn 12

User: What did I ask earlier about changing my number?

Answer: Earlier, in turn 6, you asked: How do I change my registered mobile number? [MEMORY]

Tools called: none. Buffer view: 148 tokens. Older messages dropped: True.

Recalled turns: turn 6 (cosine 0.5552), How do I change my registered mobile number?; turn 11 (cosine 0.3059), Remind me which order I complained about and what is my name?.

## Validation cases

| input | tools | answer |
| --- | --- | --- |
| '' | none | Please enter a message so I can help. |
| 'Where is ORD00026?' | none | Please provide a valid order ID in the format ORD followed by six digits. |
| 'ORD999999 never reached me' | get_order_details | I couldn't find that order. Please check the order ID and try again. |

## Scenario evaluation

| scenario | message | tools called | result | matches expected |
| --- | --- | --- | --- | --- |
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation | delay 104, INR 100, P01 | True |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation | delay 58, INR 50, P01 | True |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation | delay 30, INR 50, P01 | True |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation | delay 29, INR 0, P01 | True |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation | delay 8, INR 0, P01 | True |
| 6 | ORD999999 never reached me | get_order_details | I couldn't find that order. Please check the order ID and try again. | True |
| 7 | Where is ORD00026? | none | Please provide a valid order ID in the format ORD followed by six digits. | True |
| 8 | How long does a card refund take? | search_policy | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | True |

## Single agent or several

One agent keeps validation, tool routing and memory in a single trace.

The tools have clear inputs and a small set of responsibilities.

A shared session makes follow-up questions easier to handle.

Separate agents may help if policy research and order operations need different permissions.

An order agent could verify IDs and return delivery and risk details.

A policy agent could retrieve passages and return citations.

A coordinator could pass verified order facts and policy results to the response stage.

The additional handoffs would need their own validation and monitoring.
