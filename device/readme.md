for components of hardware implementation

All three microphones are listed at both distributors and cost about US$2–3 each in small quantities. The stock numbers below come from search snapshots that may be days or weeks old, so check the live pages before ordering.

**IM72D128V01XTMA1** (my top pick)

- **DigiKey:** the US listing shows it shipping the same day with 131,098 units in stock, at about US$2.87 for one. DigiKey limits how many one customer can buy every 30 days, but a 16–32 mic array is well under that.
- **Mouser (726-IM72D128V01XTMA1):** one snapshot showed only 111 in stock at US$2.64 each, or US$2.08 at quantity 10, while SnapEDA's distributor table listed 28,709 at Mouser. Stock looks volatile there.
- **Watch the part number:** the XTSA1 variant is out of stock and discontinued at DigiKey. Order **XTMA1**.

**IM69D130V01XTSA1** (cheapest proven option)

- **DigiKey:** 61,815 in stock, US$2.77 for one and about US$2.11 each at quantity 10.
- **Mouser (726-IM69D130V01XTSA1):** 9,687 in stock, from US$2.25 each.
- **Watch the part number:** DigiKey lists IM69D130V11XTSA2 as obsolete and recommends IM69D130**V01XTSA1** as the substitute.

**IM73D122V01XTMA1** (lowest noise)

- **DigiKey:** about US$2.73. It also has a per-customer purchase limit and a 30-week factory lead time.
- **Mouser:** availability is mixed. One older snapshot showed 0 in stock but backorderable, with 13,240 due on 9/17/2026 and a 30-week factory lead time. A Findchips listing later showed 2,022 in stock, at US$2.87 for one.

**Evaluation boards (easier for a first test)**

These "Flex" boards put the microphone on a small breakout, which saves you hand-soldering the tiny LGA package to start with.

- **KITIM72D128V01FLEXTOBO1:** the IM72D128 board, with 52 in stock at DigiKey.
- **KITIM73D122V01FLEXTOBO1:** the IM73D122 board, about €66 at DigiKey Ireland, which is expensive per channel.
- **EVALIM69D130FLEXKITTOBO1:** the IM69D130 board, which DigiKey shows out of stock with no restock date.

For the DE10 array, I'd order about 20 bare IM72D128V01XTMA1 from DigiKey (16 plus spares) and design a small PCB for them. If you want to test PDM capture first, buy one IM72D128 Flex kit. Both distributors ship internationally, but check shipping costs and import duties to Indonesia when you check out.
