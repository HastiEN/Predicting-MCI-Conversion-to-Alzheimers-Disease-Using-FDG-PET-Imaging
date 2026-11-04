# Data directories

`metadata/` contains the 615-subject cohort manifest and Grad-CAM input mapping used by the packaged experiments.

`preprocessed/whole/` is created automatically for full `(96, 160, 160)` DHW arrays.

`preprocessed/common_mean_roi/` is created automatically for fixed common-ROI `(48, 96, 96)` DHW arrays and the shared ROI template.

Both preprocessed directories are ordinary portable folders containing the real NPY arrays; they are not junctions or shortcuts.

`cache/whole/` and `cache/roi/` store indexes and preprocessing metadata. Historical absolute paths are remapped to the current package location by subject ID.

Prepared content is reused by default. It may be rebuilt from the original NIfTI and Grad-CAM sources with:

```powershell
python main.py --mode prepare --experiment whole_attention --rebuild-cache
python main.py --mode prepare --experiment roi_attention --rebuild-cache
```
