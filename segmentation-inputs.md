# Segmentation inputs for Capp

Use this reference for an automated upload form that runs pretrained cell segmentation on this Mac. Each run needs a method and membrane images. The table gives the minimum sample files for the local configurations. A ZIP of TIFF planes is an upload format that Capp would unpack and organize before calling a runner.

| Software and mode | Mandatory sample files | Conditionally required or optional |
|---|---|---|
| CShaper through Capp | Membrane TIFF ZIP for one selected timepoint | No tracing CSV is needed for the current membrane-only CShaper route. |
| CTransformer, local MDFNetBin | Membrane TIFF stack or one prepared `*_rawMemb.nii.gz` per timepoint | Optional nucleus-guided mode requires an aligned `SegNuc` volume, which can be generated from a tracing CSV. |
| CMap, nucleus-guided | Membrane TIFF stack and matching tracing CSV, **or** a prepared `RawMemb` + `SegNuc` NIfTI pair for basic segmentation | Division correction additionally reads the lineage CSV. Raw nuclear fluorescence is optional for the local configuration. |
| EmbSAM, named cells | Membrane TIFF planes and matching tracing CSV | A subset of timepoints is optional. The runner builds its working NIfTI from the TIFFs. |

## What the upload form needs to resolve

| Field | When to ask the user | What Capp can do |
|---|---|---|
| Method and mode | Choose CMap, CTransformer, CShaper, or EmbSAM. | Apply the corresponding local model and settings. |
| Sample, membrane channel, timepoint and Z-plane order | Ask for the mapping only if metadata or filenames are ambiguous, for example with mixed embryos or unlabeled channels. | `WT_Sample4-T031-P02.tif` identifies the sample, timepoint 31 and plane 2. Group by sample and timepoint, sort by numeric plane index, and retain the original timepoint numbers. Read width, height and plane count from the images. Flag duplicate or missing planes within each stack. |
| X and Y pixel size (µm/pixel) and Z-step (µm/plane) | Require an explicit value for each axis when running CMap, CTransformer, or CShaper. Offer a separate opt-in to read each value from TIFF metadata. | Apply user-entered spacing by default. Use TIFF metadata only for axes the user selected. EmbSAM segmentation and glTF mesh coordinates use array dimensions. |
| Tracing coordinates | For a CSV-based run, ask only if the tracing convention is unknown. Establish X/Y axes, coordinate units, index origin, which plane Z starts on, and which direction Z increases. If the tracing image was cropped or resized, obtain the mapping to the uploaded images. | Recognize `cell,time,x,y,z`, preserve fractional coordinates, and match rows to the original sample and timepoint. Transform points into the runner’s voxel grid. Check bounds and offer a nucleus overlay when confirming a new tracing convention. |
| Timepoint subset | Optional for each method when the ZIP contains exactly one identifiable timepoint. | Use all uploaded timepoints by default. Check that each selected timepoint has its required images and, when applicable, tracing rows. |

**Calibration example from this workspace.** All 92 planes in each of `WT_Sample4-T031.zip`, `WT_Sample6_TP058_CWap-upload-names.zip`, and `tifR.zip` report approximately 0.091062 µm/pixel in XY and 0.713349 µm between planes. CMap and CTransformer can instead use manually entered values such as 0.09 and 0.42 µm. The webpage defaults Z to 0.42 µm. Selecting TIFF metadata overrides the manual value only for the checked axis. The glTF exporter records calibration metadata without applying it to mesh coordinates.

## CShaper

- **Mandatory for Capp.** One timepoint of membrane TIFF planes in a ZIP. XY and Z spacing are resolved with Capp's normal manual-or-metadata calibration controls. No tracing CSV is required.
- **Capp supplies.** The DMapNet checkpoint `CShaper_50000.ckpt` (index and data shard), staged membrane volume, timepoint-specific config, output paths, and inference settings. Capp writes the validated `segCell.nii.gz` and membrane prediction, then runs the standard glTF exporter. Shape descriptors are available on demand, and contact export and m2nGAN/nii2NucLoc are available as separate actions after completion.

## CTransformer

- **Mandatory for the local model.** One `<sample>/RawMemb/<sample>_<time>_rawMemb.nii.gz` per timepoint. The tested MDFNetBin profile predicts membranes from a single image channel.
- **Optional.** Enable `is_nuc_labelled` for nucleus-guided cell segmentation. Supply one aligned `SegNuc/<sample>_<time>_segNuc.nii.gz` per frame, or generate it from the CSV using a consistent cell-name-to-label mapping. `RawNuc` means a fluorescence intensity image. `SegNuc` means labeled nucleus markers. The tested guided run uses `SegNuc`.
- **Capp supplies.** YAML, paths, normalization/resize settings, inference device, and the installed `CMap_model_epoch_50.pth` weights. Treat native TUNETr variants as separate model choices with their own prerequisites. For example, the stock iTUNETr config requires its own checkpoint, a raw nuclear image as a second channel, and labeled nucleus markers for its guided step. [Membrane-only config](../CTransformer/para_config/3_MDFNetBin_running_WT_Sample4_T031.yaml) · [Guided config](../CTransformer/para_config/3_MDFNetBin_running_WT_Sample6.yaml) · [Stock iTUNETr config](../CTransformer/para_config/3_TUNETr_running_iTUNETr.yaml)

## CMap

- **Mandatory for the TIFF route.** Membrane TIFFs, confirmed stack geometry and a tracing CSV covering the selected embryo and times. Preprocessing uses the cell names and coordinates to build labeled nucleus markers. The image and the markers must undergo corresponding axis, scale and Z-order transforms.
- **Prepared-volume route.** The local inference runner reads matching `RawMemb/<sample>_<time>_rawMemb.nii.gz` and `SegNuc/<sample>_<time>_segNuc.nii.gz`. For the basic `SegCell` output, this pair is sufficient when division correction is disabled. The local division-correction stage additionally reads `CDFiles/CD<sample>.csv` and the number dictionary. Use `--skip-division-combine` for isolated frames with a partial lineage.
- **Capp supplies.** The cell-name/number dictionaries, `CMap_model_epoch_50.pth`, config, working directories and generated `.pkl` cache. Check that every CSV cell name has a consistent numeric label when building the markers. [Preprocessing](../CMap/1_DataProcess.ipynb) · [Inference](../CMap/test.py) · [Division correction](../CMap/utils/ProcessLib.py)

## EmbSAM

- **Mandatory.** Extracted membrane `.tif` planes, a tracing CSV with `cell,time,x,y,z`, and an exact correspondence between the CSV and image stack. The runner matches a three-digit timepoint substring and sorts filenames lexicographically. An adapter should stage only the intended planes, with zero-padded plane numbers in the correct order.
- **Mandatory in the generated config.** Set `rootname`, `raw_path`, `CD_file`, `time_point`, `ori_shape` (original rows, columns, planes), `data_shape` (working volume dimensions), and `scale` (intensity range). Derive `ori_shape` from each stack. Use separate configurations for stacks with different dimensions. Capp can choose `data_shape` and `scale` from its processing profile.
- **Optional and app-managed.** Users may select timepoints. Capp supplies `--config_file`, `--nii_path` (working directory), `--opdir` (output directory), and the three axis-denoising checkpoints plus `sam_vit_b_01ec64.pth`. `--device` is an optional override. EmbSAM generates the SAM prompts internally. [Example config](../EmbSAM/confs/running_Emb1.txt) · [Runner](../EmbSAM/EmbSAM.py) · [CSV coordinates](../EmbSAM/segmentation/cell_identity.py)
