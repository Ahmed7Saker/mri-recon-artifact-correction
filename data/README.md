# Phantom

`subject05.npz` is the digital brain that every scan of this project images.

| Map | Meaning | Used here |
|---|---|---|
| `PD_map` | proton density | yes |
| `T1_map`, `T2_map` | relaxation times [s] | yes |
| `T2dash_map` | T2′ relaxation time [s] | no |
| `D_map` | diffusion coefficient | no |

Each map has 128 × 128 × 128 voxels. The study uses axial slice 64, resampled to 256 × 256 (see `mrisim/phantom.py`).

## Source and terms

The file is an unchanged copy of `documentation/playground_mr0/subject05.npz` from
[MRzero Core](https://github.com/MRsources/MRzero-Core) (AGPL-3.0). It is derived from subject 05 of the
[BrainWeb](https://brainweb.bic.mni.mcgill.ca/) database of anatomical models of normal brains (McConnell Brain Imaging
Centre, Montreal Neurological Institute). It is **not** covered by this repository's MIT licence.

BrainWeb asks its users to cite:

- Cocosco CA, Kollokian V, Kwan RKS, Evans AC. BrainWeb: online interface to a 3D MRI simulated brain database.
  *NeuroImage* 1997;5(4):S425.
- Kwan RKS, Evans AC, Pike GB. MRI simulation-based evaluation of image-processing and classification methods.
  *IEEE Trans Med Imaging* 1999;18(11):1085-1097.
- Kwan RKS, Evans AC, Pike GB. An extensible MRI simulator for post-processing evaluation. *Visualization in Biomedical
  Computing (VBC'96)*, LNCS 1131:135-140, 1996.
- Collins DL, Zijdenbos AP, Kollokian V, et al. Design and construction of a realistic digital brain phantom.
  *IEEE Trans Med Imaging* 1998;17(3):463-468.
