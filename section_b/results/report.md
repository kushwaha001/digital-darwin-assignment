| Model | Valid JSON | Field F1 (micro) | Exact match |
|---|---|---|---|
| Qwen3-1.7B base (no fine-tuning) | 99.5% | 0.805 | 38.0% |
| Qwen3-1.7B + LoRA (ours) | 100.0% | 0.987 | 94.5% |
| Same adapter, loaded from Hugging Face | 100.0% | 0.987 | 94.5% |

Per-field F1:

| Field | base | fine-tuned |
|---|---|---|
| intent | 0.777 | 1.000 |
| sentiment | 0.675 | 0.995 |
| order_id | 0.984 | 1.000 |
| product_name | 0.811 | 0.912 |
| city | 0.922 | 1.000 |
| amount_inr | 0.579 | 1.000 |

Fine-tuned model errors on the test set: 11 of 200 rows.

**Example 1** (`test-00014`, wrong field: product_name)

> Hello ji, Order SM2312155, address Dehradun ka hai. Aaj delivery bahut late hai, eggs tray party ke liye chahiye tha. Society ke guard ne bola koi parcel le ke nahi aaya gate pe. Main 4 saal se aapka customer hoon. App ka chat bhi try kiya par loading hi hota raha. Main ghar se kaam karta hoon, meeting ke beech mein order kiya tha. Bilkul faltu experience. Updated time batao.

| Field | Gold | Predicted |
|---|---|---|
| product_name | eggs tray | eggs tray party |

Why: _to be written after reading the example_

**Example 2** (`test-00083`, wrong field: sentiment)

> Hello ji, Order ID OD23908 hai. Refund ka status kya hai? Ek hafta ho gaya. Order 4 tareekh ko kiya tha. Ghar pe hum 4 log hain. Delivery wale ne ek baar call kiya tha par awaaz clear nahi thi. Ghar pe mehmaan aane wale the isliye ye order kiya tha. Checkout pe normal delivery select ki thi. Pichli baar jaldi help ki thi, thanks! App ka chat bhi try kiya par loading hi hota raha. Bacche dopahar se iska wait kar rahe the. Rider ke liye note daala tha ki aane se pehle call kare. Main ghar se kaam karta hoon, meeting ke beech mein order kiya tha. Update do please.

| Field | Gold | Predicted |
|---|---|---|
| sentiment | positive | neutral |

Why: _to be written after reading the example_

**Example 3** (`test-00166`, wrong field: product_name)

> Hi, Order ID O38148 hai. Aaj delivery bahut late hai, phenyl 1L party ke liye chahiye tha. Society ke guard ne bola koi parcel le ke nahi aaya gate pe. Maine 5 packet mangwaye the. App ka chat bhi try kiya par loading hi hota raha. Mummy is hafte hamare saath hain aur unko ye subah chahiye tha. Bilkul faltu experience. Ghar pe mehmaan aane wale the isliye ye order kiya tha. Delivery wale ne ek baar call kiya tha par awaaz clear nahi thi. Kab tak aayega bata do.

| Field | Gold | Predicted |
|---|---|---|
| product_name | phenyl 1L | phenyl 1L party |

Why: _to be written after reading the example_

**Example 4** (`test-00147`, wrong field: product_name)

> Hi, Order OD15548 ke baare mein. Aaj delivery bahut late hai, peanut butter party ke liye chahiye tha. Society ke guard ne bola koi parcel le ke nahi aaya gate pe. Maine 5 packet mangwaye the. Recent order ke baare mein likh raha hoon. App ka chat bhi try kiya par loading hi hota raha. Kab tak aayega bata do.

| Field | Gold | Predicted |
|---|---|---|
| product_name | peanut butter | peanut butter party |

Why: _to be written after reading the example_

**Example 5** (`test-00046`, wrong field: product_name)

> Hello bhaiya, Mera order O93053 Ranchi mein deliver hona tha. Aaj delivery bahut late hai, Kissan jam party ke liye chahiye tha. Order 4 tareekh ko kiya tha. App pe 35 minute dikha raha tha. Mummy is hafte hamare saath hain aur unko ye subah chahiye tha. Bilkul faltu experience. Society ke guard ne bola koi parcel le ke nahi aaya gate pe. Office se likh raha hoon, email pe reply karna. Main har weekend isi store se order karta hoon. Delivery wale ne ek baar call kiya tha par awaaz clear nahi thi. App ka chat bhi try kiya par loading hi hota raha. Kab tak aayega bata do.

| Field | Gold | Predicted |
|---|---|---|
| product_name | Kissan jam | Kissan jam party |

Why: _to be written after reading the example_

