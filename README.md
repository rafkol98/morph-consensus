# Morphological Consensus as a Signal of Transcriptomic Similarity

This repository contains the code for our study investigating whether agreement across histology foundation models in identifying morphological relationships is informative of transcriptomic similarity.

We define morphological consensus as the number of histology encoders that identify a patch as a nearest neighbour of a given query patch. Using eight pretrained histology encoders and 679 spatial transcriptomics samples spanning 25 organs from HEST-1K, we investigate the association between morphological consensus and transcriptomic similarity, its robustness to spatial proximity and individual-encoder similarity, and the contribution of cellular composition.

The notebooks also examine the robustness of this association to encoder selection and demonstrate its computational utility through consensus-guided transcriptomic reconstruction

## Notebooks

- [01 Encoder agreement](notebooks/01_encoder_agreement.ipynb) measures nearest-neighbour overlap between encoders.
- [02 Consensus and RNA similarity](notebooks/02_consensus_rna_similarity.ipynb) measures the association before and after spatial matching.
- [03 Individual encoder control](notebooks/03_individual_encoder_control.ipynb) tests the association after also matching on reference-encoder similarity.
- [04 Cellular composition](notebooks/04_cellular_composition.ipynb) compares cell-type composition in lung Xenium tissue and tests whether the RNA similarity difference persists under compositional constraints.
- [05 Molecular reconstruction](notebooks/05_molecular_reconstruction.ipynb) compares neighbour-weighting strategies for reconstructing RNA profiles in ten-fold cross-validation.
- [06 Encoder subset analysis](notebooks/06_encoder_subset_analysis.ipynb) tests robustness across all 247 subsets of two to eight encoders.
