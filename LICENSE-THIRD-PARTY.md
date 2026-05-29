<!-- Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL) -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# License Exceptions and Third-Party Notices

Third-party dependencies used by this repository may have licenses different
from `AGPL-3.0-or-later`.

### faiss
GitHub: [facebookresearch/faiss](https://github.com/facebookresearch/faiss)

Description: Library for efficient similarity search and clustering of dense
vectors, with CPU and GPU backends used for nearest-neighbor retrieval.

Folder: `thirdparty/faiss`

Copyright and license:
```
Copyright (c) Facebook, Inc. and its affiliates.

MIT License
```

### ONNX Runtime (binary distribution)
GitHub: [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime)

Description: Runtime engine for executing ONNX models, used here for MegaLoc
descriptor inference.

Folder: `thirdparty/onnxruntime-linux-x64-gpu-1.22.0`

Copyright and license:
```
Copyright (c) Microsoft Corporation

MIT License
```

Additional third-party attributions used by ONNX Runtime are provided by the
upstream distribution in:
`thirdparty/onnxruntime-linux-x64-gpu-1.22.0/ThirdPartyNotices.txt`.

### MegaLoc model weights
GitHub: [gmberton/MegaLoc](https://github.com/gmberton/MegaLoc)

Description: Pretrained visual place recognition model weights loaded with:
```python
import torch
model = torch.hub.load("gmberton/MegaLoc", "get_trained_model")
```

Folder: `assets/visual_place_recognition/megaloc_onnx_model/megaloc.onnx`

Copyright and license:
```
Copyright (c) 2024 Gabriele Berton
Copyright (c) 2024 Carlo Masone

MIT License
```
