
We simulate transaction graph behavior using account-merchant interactions.

We construct:
- node-level signals (account frequency)
- edge strength (account-merchant repetition)
- anomaly detection (Isolation Forest)
- supervised correction layer (Logistic Regression)

This hybrid design captures both:
- unknown fraud patterns (unsupervised)
- known labeled structure (supervised)
