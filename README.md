# PSQR

**Geometry-Aligned Few-Qubit Learning for Local Positive-Semidefinite Descriptors**

Schmidt-QPP encodes the two eigenvalues of a local structure tensor as the Schmidt probabilities of a qubit pair. Two trainable layers re-upload gradient energy and directional balance to score candidate corners.

![Frozen Schmidt-QPP detector on a single held-out corner as Gaussian noise increases](media/gaussian.gif)

The same noise field is scaled from 0 to 0.08. At 0.04 the detector returns one hit and eight false positives, as in Fig. 2A. [3D motion video](media/motion-3d.mp4) shows the earlier motion-adapted, phase-coordinate QNN, not the Schmidt checkpoint.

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
