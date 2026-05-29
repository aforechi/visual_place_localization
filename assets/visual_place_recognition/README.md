<!-- Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL) -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Visual Place Recognition

Download MegaLoc ONNX model for visual place recognition by following:
*Note: due to size, the models are saved as a tar.gz file in Google Drive.*

```bash
cd assets/visual_place_recognition
wget -O "megaloc_onnx_model.tar.gz" "https://drive.usercontent.google.com/download?id=1M2NN7Kev_0jqdSxDz5S9ANR1jhg6wLgu&export=download&confirm=yes"
tar -xvf megaloc_onnx_model.tar.gz
rm megaloc_onnx_model.tar.gz
cd ../..
```

Model provenance:
```python
import torch
model = torch.hub.load("gmberton/MegaLoc", "get_trained_model")
```

Model license:
- Repository: `gmberton/MegaLoc`
- License: `MIT`
- Copyright: `2024 Gabriele Berton`, `2024 Carlo Masone`
- See [LICENSE-THIRD-PARTY.md](../../LICENSE-THIRD-PARTY.md) for details.
