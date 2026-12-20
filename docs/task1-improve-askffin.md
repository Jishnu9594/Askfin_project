# Task 1 — Three improvements to AskFfin

Tested live AskFfin (Spain/Málaga) and its public chat/search APIs, Dec 2026. Ordered by priority.

## 1. Ground policy answers in a versioned source, with citations and evals

- **Evidence:** cancellation was “free at any time” and a 24-hours-before-pickup question got “contact support” (policy: free up to 48h); fuel was “same level / no charges” (policy: full-to-full); age was “usually 21 to 23” with invented young-driver fees (“10 EUR/day, max 200 EUR” and “$10–30/day”).
- **Why:** wrong policy answers create refunds, complaints and support cost; agents cannot reuse uncited replies.
- **Build:** one canonical, versioned policy per market with effective dates and owner. Retrieve only relevant clauses, require citations, validate numbers/currencies/contradictions, and fail closed to the exact clause plus policy link. Build an offline eval set from the top 50 policy questions and real transcripts; log policy version/citation and route low-confidence answers to a human.
- **Measure:** hallucination rate (<1%), citation coverage (100%), policy escalations per 1,000 chats, agent reuse rate.

## 2. Make booking single-shot slot filling with date validation

- **Evidence:** “I want to book a car” inherited Spain from earlier context; “Book a car for tomorrow” extracted no date; “10 July 2026” was accepted then rolled to 2027; 2026 dates returned 0 cars while July 2027 returned 20; age was re-asked despite being in the message.
- **Why:** booking is the revenue path; extra turns and invalid searches lose conversion.
- **Build:** extract city, pick-up/return dates and times, and driver age from the first booking message. Reject past dates in the pick-up location, derive country from city rather than stale `topic_country`, call `search_cars` once city and dates exist, persist a draft, ask only for missing slots, and confirm the parsed summary (“Málaga, 10–17 Jul 2027, driver 22”).
- **Measure:** first-turn slot capture, turns-to-search, search conversion, invalid-date rate, drop-off after search.

## 3. Answer price and vehicle questions from live search data

- **Evidence:** “Is it expensive?” gave generic seasonality copy, not a quote. “What is the deposit for that car?” failed without a selected car but worked with `booking_context`; the search API already returns inventory and deposit/excess.
- **Why:** price and “which car?” are high-intent questions; generic copy sends customers back to the funnel.
- **Build:** for price, availability, deposit, excess, transmission or fuel questions about a car, call live search and answer from the quote/vehicle record (“from €X for Y days” with quote time and car link). Never invent amounts; cache briefly and show expiry; ask for city/dates if missing.
- **Measure:** price/availability resolution, quote-to-search and search-to-book conversion, price escalations.

Ship 1 → 2 → 3, reusing the same transcript and eval pipeline.
