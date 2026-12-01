# PSQR

**Geometry-Aligned Few-Qubit Learning for Local Positive-Semidefinite Descriptors**

Schmidt-QPP encodes the two eigenvalues of a local structure tensor as the Schmidt probabilities of a qubit pair. Two trainable layers re-upload gradient energy and directional balance to score candidate corners.

### Gaussian noise: four detectors, one corner

![Same-frame comparison of Logistic, FAST, MLP and Schmidt-QPP as Gaussian noise increases](media/gaussian-comparison.gif)

All four methods see the same noise field, scaled from 0 to 0.08. At 0.04 (Fig. 2A), all four find the annotated corner; Logistic, FAST, MLP and Schmidt-QPP return 34, 26, 9 and 8 false positives, respectively.

### 3D motion: detector comparison

https://github.com/user-attachments/assets/d11a6d6f-e38e-4150-9b34-0a9ae5f518c4

[Full-resolution MP4](media/motion-3d.mp4) · The QNN in this clip is the motion-adapted phase-coordinate model.

```sh
python -m pip install -r requirements.txt
python benchmark.py  # Table 2: five circuits, five shared seeds, 15,000 test patches
python noise.py      # Figure 2B/C estimates from stored detections and per-run AP
python hardware.py   # Replay the two Quafu panels offline from measured counts
python demo.py       # Regenerate the animation above
python train.py      # Fit a new Schmidt-QPP on the provided training split
```

[Circuit and PSQR encodings](model.py) · [Z-basis circuit](data/example_Z.qasm) · [X-basis circuit](data/example_X0.qasm)

The validation-selected shared seeds are 1281–1285. Hardware replay uses a separate frozen classifier and compares its decisions with ideal inference on 20 selected patches per chip.
