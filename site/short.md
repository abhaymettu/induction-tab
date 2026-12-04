What does a transformer do at the moment it learns to copy? The tab trains one on your own GPU, in hand-written WGSL, until the copy advantage reaches 2 nats. Then you can type at it and silence its heads.

- Seeds 1 to 5 reach the event in a median of 4.9 s on an M4 Pro with drawing off.
- The tab's model matches PyTorch on the same event step and anchor step on 64 of 64 seeds.
- On a smaller model, with Howe's language, tiling the repeats fires on 16 of 16 seeds by step 8000 and the clone rule on 2 of 16.
- Tying weights delays the event, with time ratios of 1.55, 2.31 and 3.27 at depths 2, 3 and 4 at lr 3e-3.

A tab is slower than native, 10.3 ms per step against 5.5 for PyTorch on MPS. A rescaled threshold I preregistered failed on one arm, 0.903 against 0.901.
