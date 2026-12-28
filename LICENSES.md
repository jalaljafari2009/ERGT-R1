# Licences

## This package

The code, the generated A3 data, the checkpoints, the results and the documentation of this package are part
of the ERGT project. They are covered by the
[ERGT Attribution and Reserved Commercial Rights License](registered_study/LICENSE), version 1.0,
copyright (c) 2026 Jalal Jafari. It allows viewing, running, copying and modifying the material for personal,
educational, academic or internal non-commercial research, with attribution. The licence text is decisive.
The address of this package is https://github.com/jalaljafari2009/ERGT-R1.

The material below comes from other sources and keeps its own terms.

## CLUTRR

- Source: K. Sinha, S. Sodhani, J. Dong, J. Pineau and W. L. Hamilton, *CLUTRR: A Diagnostic Benchmark for
  Inductive Reasoning from Text*, EMNLP-IJCNLP 2019, https://github.com/facebookresearch/clutrr. The data files
  were obtained from https://github.com/kliang5/CLUTRR_huggingface_dataset.
- Licence: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- CLUTRR data files: `natural_text_nt3/data/gen_train234_test2to10/` and
  `natural_text_nt3/data/gen_train23_test2to10/`.
- Adapted from CLUTRR: `natural_text_nt3/data/nt3/` (training and validation stories with corrected relation
  directions, sentence templates, names, and new stories written with these templates) and the relation words in
  `natural_text_nt3/ergt_text/kinship.py`. These parts may be used for non-commercial purposes only, with credit
  to CLUTRR.

## GloVe

- Source: J. Pennington, R. Socher and C. D. Manning, *GloVe: Global Vectors for Word Representation*,
  EMNLP 2014, https://nlp.stanford.edu/projects/glove/.
- Licence: [Public Domain Dedication and License](https://opendatacommons.org/licenses/pddl/).
- File: `natural_text_nt3/data/word_vectors/` in the full archive, the 50,000 most frequent words of the
  6B 100-dimensional vectors.
