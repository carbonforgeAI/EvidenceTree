# UCI Concrete source and reuse terms

The frozen artifacts in this directory derive from the **Concrete Compressive
Strength** dataset (UCI Machine Learning Repository dataset 165), donated by
Prof. I-Cheng Yeh of Chung-Hua University on August 3, 2007.

The archive's `Concrete_Readme.txt` states that reuse of the database is
unlimited provided that the copyright notice for Prof. I-Cheng Yeh and the
following publication are retained:

> I-Cheng Yeh, “Modeling of strength of high performance concrete using
> artificial neural networks,” *Cement and Concrete Research*, 28(12),
> 1797–1808, 1998.

Copyright: Prof. I-Cheng Yeh. The original notice bundled with the local source
archive has SHA-256
`5cd3cdb31d3cfd68287daa6b22ed0541d6932113e83ee0980ced63641af3441d`.
The raw UCI table is not redistributed in this paper bundle; this directory
contains only the execution ledger and derived discovery artifacts used to
reproduce Figure 1.

## Redaction

The ledger and the manifest are redacted: the absolute path of the checkout in
which the session ran is replaced by `/home/user/evidence-tree`, and the
digests computed over that path are recomputed. `paper/README.md` lists the
changed fields; nothing else differs from the recorded session.
